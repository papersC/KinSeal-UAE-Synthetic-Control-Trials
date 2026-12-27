// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

/// @notice Consortium contract for precommitted generative control arms.
/// Intended for a permissioned ledger hosted within the UAE.
contract KinSeal {
    int256 internal constant S = 1_000_000_000;

    enum State {
        None, Proposed, Enrolling, Committing, Revealing, Randomized,
        Generated, FallbackEnrolling, FallbackRandomized, FallbackGenerated,
        BorrowingFixed, Finalized, Aborted
    }

    struct Protocol {
        bytes32 modelHash;
        bytes32 generationHash;
        bytes32 analysisHash;
        bytes32 historicalHash;
        int256[2] sigma2;
        int256 rho;
    }

    struct Patient {
        bytes32 patientId;
        bytes32 familyId;
        address hospital;
        uint8 subgroup;
        uint8 arm;
        bool observed;
        int256 outcome;
        int256 syntheticMean;
    }

    struct Trial {
        address sponsor;
        State state;
        Protocol protocol;
        bytes32 protocolHash;
        bytes32 cohortHash;
        bytes32 seed;
        bytes32[2] generatedHash;
        uint256[2] generatedAttestations;
        bool ethicsApproved;
        uint256 hospitalApprovals;
        uint256[2] initialCounts;
        uint256[2] fallbackCounts;
        uint256 commits;
        uint256 reveals;
        uint256 deadline;
        uint256 controlObserved;
        uint256 treatedObserved;
        uint256 fallbackControlObserved;
        int256[2] weights;
        int256[2] initialWeights;
        bool fallbackTriggered;
        int256 estimate;
        int256 variance;
        bool significant;
    }

    address public immutable admin;
    address public immutable ethics;
    mapping(address => bool) public hospitals;
    mapping(address => bool) public auditors;
    address[3] public committee;

    uint256 public trialCount;
    mapping(uint256 => Trial) public trials;
    mapping(uint256 => Patient[]) public patients;
    mapping(uint256 => mapping(address => bool)) public approvedHospital;
    mapping(uint256 => mapping(bytes32 => bool)) public historicalPatient;
    mapping(uint256 => mapping(bytes32 => bool)) public historicalFamily;
    mapping(uint256 => mapping(bytes32 => bool)) public enrolledPatient;
    mapping(uint256 => mapping(address => bytes32)) public commitments;
    mapping(uint256 => mapping(address => bool)) public revealed;
    mapping(uint256 => mapping(address => bytes32)) public revealsByMember;
    mapping(uint256 => mapping(uint256 => mapping(address => bool))) public attested;

    event TrialProposed(uint256 indexed trialId, address sponsor, bytes32 protocolHash);
    event StateChanged(uint256 indexed trialId, State state);
    event RandomizedEvent(uint256 indexed trialId, uint256 stage, bytes32 seed);
    event BorrowingComputed(uint256 indexed trialId, int256 weight0, int256 weight1, bool fallbackTriggered);
    event TrialFinalized(uint256 indexed trialId, int256 estimate, int256 variance, bool significant);

    constructor(address _ethics, address[3] memory _committee, address[] memory _hospitals, address[] memory _auditors) {
        require(_ethics != address(0), "ethics");
        require(_hospitals.length >= 2 && _auditors.length >= 2, "roles");
        admin = msg.sender;
        ethics = _ethics;
        for (uint256 i=0; i<3; i++) {
            require(_committee[i] != address(0), "committee");
            for (uint256 j=0; j<i; j++) require(_committee[i] != _committee[j], "duplicate committee");
            committee[i] = _committee[i];
        }
        for (uint256 i=0; i<_hospitals.length; i++) hospitals[_hospitals[i]] = true;
        for (uint256 i=0; i<_auditors.length; i++) {
            require(_auditors[i] != address(0), "auditor");
            auditors[_auditors[i]] = true;
        }
    }

    function _set(uint256 id, State s) internal {
        trials[id].state = s;
        emit StateChanged(id, s);
    }

    function _committeeIndex(address a) internal view returns (bool) {
        return a == committee[0] || a == committee[1] || a == committee[2];
    }

    function propose(Protocol calldata p) external returns (uint256 id) {
        require(msg.sender != ethics && !auditors[msg.sender] && !_committeeIndex(msg.sender), "sponsor separation");
        require(p.modelHash != bytes32(0) && p.generationHash != bytes32(0) &&
                p.analysisHash != bytes32(0) && p.historicalHash != bytes32(0), "missing commitment");
        require(p.sigma2[0] > 0 && p.sigma2[1] > 0 && p.rho >= 0 && p.rho <= S, "calibration");
        id = ++trialCount;
        Trial storage t = trials[id];
        t.sponsor = msg.sender;
        t.protocol = p;
        t.protocolHash = keccak256(abi.encode(block.chainid, address(this), id, msg.sender, p));
        _set(id, State.Proposed);
        emit TrialProposed(id, msg.sender, t.protocolHash);
    }

    function registerHistorical(uint256 id, bytes32[] calldata patientIds, bytes32[] calldata familyIds)
        external
    {
        Trial storage t = trials[id];
        require(msg.sender == t.sponsor && t.state == State.Proposed, "historical state");
        require(!t.ethicsApproved && t.hospitalApprovals == 0, "historical frozen");
        require(patientIds.length == familyIds.length, "length");
        for (uint256 i=0; i<patientIds.length; i++) {
            require(patientIds[i] != bytes32(0) && familyIds[i] != bytes32(0), "empty id");
            historicalPatient[id][patientIds[i]] = true;
            historicalFamily[id][familyIds[i]] = true;
        }
    }

    function approve(uint256 id, bytes32 expectedProtocolHash) external {
        Trial storage t = trials[id];
        require(t.state == State.Proposed, "approval state");
        require(expectedProtocolHash == t.protocolHash, "protocol mismatch");
        require(msg.sender != t.sponsor, "sponsor approval");
        if (msg.sender == ethics) {
            require(!t.ethicsApproved, "already approved");
            t.ethicsApproved = true;
        } else {
            require(hospitals[msg.sender] && !approvedHospital[id][msg.sender], "approver");
            approvedHospital[id][msg.sender] = true;
            t.hospitalApprovals++;
        }
    }

    function openEnrollment(uint256 id) external {
        Trial storage t = trials[id];
        require(t.state == State.Proposed && t.ethicsApproved && t.hospitalApprovals >= 2, "approvals required");
        t.cohortHash = t.protocolHash;
        _set(id, State.Enrolling);
    }

    function enroll(uint256 id, bytes32[] calldata patientIds, bytes32[] calldata familyIds, uint8[] calldata subgroups)
        external
    {
        Trial storage t = trials[id];
        require(hospitals[msg.sender] && approvedHospital[id][msg.sender], "hospital");
        require(t.state == State.Enrolling || t.state == State.FallbackEnrolling, "enrollment state");
        require(patientIds.length == familyIds.length && patientIds.length == subgroups.length, "length");
        bool fb = t.state == State.FallbackEnrolling;
        for (uint256 i=0; i<patientIds.length; i++) {
            bytes32 pid = patientIds[i];
            bytes32 fid = familyIds[i];
            uint8 k = subgroups[i];
            require(pid != bytes32(0) && fid != bytes32(0) && k < 2, "patient data");
            require(!enrolledPatient[id][pid] && !historicalPatient[id][pid], "duplicate patient");
            require(!historicalFamily[id][fid], "historical family overlap");
            if (fb) {
                require(t.fallbackCounts[k] < 8, "fallback full");
                t.fallbackCounts[k]++;
            } else {
                require(t.initialCounts[k] < 32, "cohort full");
                t.initialCounts[k]++;
            }
            enrolledPatient[id][pid] = true;
            patients[id].push(Patient({
                patientId: pid, familyId: fid, hospital: msg.sender,
                subgroup: k, arm: 0, observed: false, outcome: 0, syntheticMean: 0
            }));
            t.cohortHash = keccak256(abi.encode(t.cohortHash, pid, fid, k, msg.sender, fb));
        }
    }

    function closeEnrollment(uint256 id) external {
        Trial storage t = trials[id];
        if (t.state == State.Enrolling) {
            require(t.initialCounts[0] == 32 && t.initialCounts[1] == 32, "incomplete cohort");
            t.deadline = block.timestamp + 1 days;
            _set(id, State.Committing);
        } else {
            require(t.state == State.FallbackEnrolling, "close state");
            require(t.fallbackCounts[0] == 8 && t.fallbackCounts[1] == 8, "incomplete fallback");
            bytes32 fs = keccak256(abi.encode("fallback-randomization", t.seed, t.cohortHash));
            _assign(id, 64, 80, 4, fs);
            _set(id, State.FallbackRandomized);
            emit RandomizedEvent(id, 1, fs);
        }
    }

    function commitRandomness(uint256 id, bytes32 commitment) external {
        Trial storage t = trials[id];
        require(t.state == State.Committing && block.timestamp <= t.deadline, "commit state");
        require(_committeeIndex(msg.sender) && commitments[id][msg.sender] == bytes32(0), "committer");
        require(commitment != bytes32(0), "empty commitment");
        commitments[id][msg.sender] = commitment;
        t.commits++;
        if (t.commits == 3) _set(id, State.Revealing);
    }

    function revealRandomness(uint256 id, bytes32 secret) external {
        Trial storage t = trials[id];
        require(t.state == State.Revealing && block.timestamp <= t.deadline, "reveal state");
        require(_committeeIndex(msg.sender) && !revealed[id][msg.sender], "revealer");
        require(commitments[id][msg.sender] ==
            keccak256(abi.encode(block.chainid, address(this), id, msg.sender, secret)), "bad reveal");
        revealed[id][msg.sender] = true;
        revealsByMember[id][msg.sender] = secret;
        t.reveals++;
        if (t.reveals == 3) {
            t.seed = keccak256(abi.encode(
                block.chainid, address(this), id, t.protocolHash, t.cohortHash,
                revealsByMember[id][committee[0]],
                revealsByMember[id][committee[1]],
                revealsByMember[id][committee[2]]
            ));
            _assign(id, 0, 64, 8, t.seed);
            _set(id, State.Randomized);
            emit RandomizedEvent(id, 0, t.seed);
        }
    }

    function _assign(uint256 id, uint256 start, uint256 end, uint256 controls, bytes32 seedValue) internal {
        uint256[80] memory priority;
        for (uint256 i=start; i<end; i++) {
            priority[i] = uint256(keccak256(abi.encode("allocation", seedValue, i)));
        }
        for (uint256 i=start; i<end; i++) {
            uint256 rank = 0;
            for (uint256 j=start; j<end; j++) {
                if (patients[id][j].subgroup == patients[id][i].subgroup &&
                    (priority[j] < priority[i] || (priority[j] == priority[i] && j < i))) {
                    rank++;
                }
            }
            patients[id][i].arm = rank < controls ? 0 : 1;
        }
    }

    function generationSeed(uint256 id, uint256 stage) external view returns (bytes32) {
        Trial storage t = trials[id];
        require(t.seed != bytes32(0) && stage < 2, "seed unavailable");
        return keccak256(abi.encode("generation", t.seed, stage));
    }

    function generationDigest(uint256 id, uint256 stage, int256[] calldata means) public view returns (bytes32) {
        Trial storage t = trials[id];
        require(t.seed != bytes32(0) && stage < 2, "seed unavailable");
        bytes32 gs = keccak256(abi.encode("generation", t.seed, stage));
        return keccak256(abi.encode(id, stage, gs, t.protocol.modelHash, t.protocol.generationHash,
                                    keccak256(abi.encode(means))));
    }

    /// @notice Two independent auditors must reproduce identical generated counterfactual means.
    function attestGeneration(uint256 id, uint256 stage, int256[] calldata means, bytes32 modelHash) external {
        Trial storage t = trials[id];
        require(auditors[msg.sender] && msg.sender != t.sponsor, "auditor");
        require((stage == 0 && t.state == State.Randomized) ||
                (stage == 1 && t.state == State.FallbackRandomized), "generation state");
        require(modelHash == t.protocol.modelHash, "model mismatch");
        require(means.length == (stage == 0 ? 64 : 16), "generation length");
        require(!attested[id][stage][msg.sender], "already attested");
        bytes32 digest = generationDigest(id, stage, means);
        if (t.generatedAttestations[stage] == 0) {
            t.generatedHash[stage] = digest;
            uint256 start = stage == 0 ? 0 : 64;
            for (uint256 i=0; i<means.length; i++) {
                require(means[i] >= -100*S && means[i] <= 100*S, "value range");
                patients[id][start+i].syntheticMean = means[i];
            }
        } else {
            require(t.generatedHash[stage] == digest, "generation disagreement");
        }
        attested[id][stage][msg.sender] = true;
        t.generatedAttestations[stage]++;
        if (t.generatedAttestations[stage] == 2) {
            _set(id, stage == 0 ? State.Generated : State.FallbackGenerated);
        }
    }

    function submitOutcomes(uint256 id, uint256[] calldata indices, int256[] calldata values) external {
        Trial storage t = trials[id];
        require(indices.length == values.length, "length");
        for (uint256 j=0; j<indices.length; j++) {
            uint256 i = indices[j];
            require(i < patients[id].length, "index");
            Patient storage p = patients[id][i];
            require(msg.sender == p.hospital, "outcome hospital");
            require(!p.observed, "outcome already recorded");
            require(values[j] >= -100*S && values[j] <= 100*S, "value range");
            if (p.arm == 0) {
                if (i < 64) {
                    require(t.state == State.Generated, "control state");
                    t.controlObserved++;
                } else {
                    require(t.state == State.FallbackGenerated, "fallback control state");
                    t.fallbackControlObserved++;
                }
            } else {
                require(t.state == State.BorrowingFixed, "treated outcomes sealed");
                t.treatedObserved++;
            }
            p.outcome = values[j];
            p.observed = true;
        }
    }

    function _mul(int256 a, int256 b) internal pure returns (int256) { return a*b/S; }
    function _div(int256 a, int256 b) internal pure returns (int256) { return a*S/b; }

    function _sqrt(uint256 x) internal pure returns (uint256 y) {
        if (x == 0) return 0;
        y = x;
        uint256 z = (x+1)/2;
        while (z < y) {
            y = z;
            z = (x/z+z)/2;
        }
    }

    struct ControlStats {
        int256 mean;
        int256 variance;
        int256 secondMoment;
    }

    function _controlStats(Patient[] memory ps, uint256 k, int256 sigma2, int256 rho)
        internal pure returns (ControlStats memory cs)
    {
        int256 n = 0;
        int256 sum = 0;
        for (uint256 i=0; i<ps.length; i++) {
            if (ps[i].arm == 0 && ps[i].subgroup == k) {
                n++;
                sum += ps[i].outcome-ps[i].syntheticMean;
            }
        }
        require(n > 0, "no controls");
        cs.mean = sum/n;
        int256 familyTerm = 0;
        int256 clusterSquares = 0;
        int256 families = 0;
        int256 squares = 0;
        for (uint256 i=0; i<ps.length; i++) {
            if (ps[i].arm != 0 || ps[i].subgroup != k) continue;
            int256 r = ps[i].outcome-ps[i].syntheticMean;
            squares += _mul(r,r);
            bool first = true;
            for (uint256 j=0; j<i; j++) {
                if (ps[j].arm == 0 && ps[j].subgroup == k && ps[j].familyId == ps[i].familyId) {
                    first = false;
                    break;
                }
            }
            if (first) {
                int256 count = 0;
                int256 centered = 0;
                for (uint256 j=i; j<ps.length; j++) {
                    if (ps[j].arm == 0 && ps[j].subgroup == k && ps[j].familyId == ps[i].familyId) {
                        count++;
                        centered += ps[j].outcome-ps[j].syntheticMean-cs.mean;
                    }
                }
                families++;
                familyTerm += count*S + rho*count*(count-1);
                clusterSquares += _mul(centered,centered);
            }
        }
        int256 pre = _mul(sigma2,familyTerm)/(n*n);
        int256 emp = families > 1 ? clusterSquares*families/(families-1)/(n*n) : pre;
        cs.variance = (pre+emp)/2;
        if (cs.variance < 1) cs.variance = 1;
        cs.secondMoment = squares/n;
    }

    function _weight(ControlStats memory cs, int256 sigma2) internal pure returns (int256) {
        int256 z2 = _div(_mul(cs.mean,cs.mean),cs.variance);
        int256 excess = z2 > S ? (z2-S)/4 : int256(0);
        int256 w = _div(9*S/10, S+_mul(excess,excess));
        int256 q = _div(cs.secondMoment,sigma2);
        int256 de = q > 3*S/2 ? q-3*S/2 : int256(0);
        return _div(w,S+_mul(de,de));
    }

    function assessControls(uint256 id) external {
        Trial storage t = trials[id];
        require(t.state == State.Generated && t.controlObserved == 16, "controls incomplete");
        Patient[] memory ps = patients[id];
        bool fb = false;
        for (uint256 k=0; k<2; k++) {
            ControlStats memory cs = _controlStats(ps,k,t.protocol.sigma2[k],t.protocol.rho);
            t.weights[k] = _weight(cs,t.protocol.sigma2[k]);
            t.initialWeights[k] = t.weights[k];
            if (t.weights[k] < S/2) fb = true;
        }
        t.fallbackTriggered = fb;
        emit BorrowingComputed(id,t.weights[0],t.weights[1],fb);
        _set(id,fb ? State.FallbackEnrolling : State.BorrowingFixed);
    }

    function closeFallback(uint256 id) external {
        Trial storage t = trials[id];
        require(t.state == State.FallbackGenerated && t.fallbackControlObserved == 8, "fallback controls incomplete");
        for (uint256 k=0; k<2; k++) {
            if (t.initialWeights[k] < S/2) t.weights[k] = 0;
        }
        emit BorrowingComputed(id,t.weights[0],t.weights[1],true);
        _set(id,State.BorrowingFixed);
    }

    struct FinalStats {
        int256[2][2] n;
        int256[2][2] mean;
        int256[2][2] variance;
        int256[2][2] scale;
        int256 nt;
        int256 estimate;
        int256 extra;
    }

    function finalizeTrial(uint256 id) external {
        Trial storage t = trials[id];
        require(t.state == State.BorrowingFixed, "final state");
        Patient[] memory ps = patients[id];
        FinalStats memory f;
        for (uint256 i=0; i<ps.length; i++) {
            require(ps[i].observed, "outcomes incomplete");
            f.n[ps[i].arm][ps[i].subgroup]++;
            f.mean[ps[i].arm][ps[i].subgroup] += ps[i].outcome-ps[i].syntheticMean;
            if (ps[i].arm == 1) f.nt++;
        }
        for (uint256 a=0; a<2; a++) {
            for (uint256 k=0; k<2; k++) {
                require(f.n[a][k] > 1, "insufficient arm");
                f.mean[a][k] /= f.n[a][k];
            }
        }
        int256[] memory coef = new int256[](ps.length);
        int256[] memory u = new int256[](ps.length);
        int256[] memory cs = new int256[](ps.length);
        for (uint256 k=0; k<2; k++) {
            int256 alpha = f.n[1][k]*S/f.nt;
            int256 w = t.weights[k];
            ControlStats memory st = _controlStats(ps,k,t.protocol.sigma2[k],t.protocol.rho);
            int256 aw = _mul(alpha,w);
            f.extra += _mul(_mul(aw,aw),(_mul(st.mean,st.mean)+st.variance)/4);
            for (uint256 i=0; i<ps.length; i++) {
                if (ps[i].subgroup != k) continue;
                uint256 a = ps[i].arm;
                coef[i] = a == 1 ? S/f.nt : -_div(_mul(alpha,S-w),f.n[0][k]*S);
                int256 r = ps[i].outcome-ps[i].syntheticMean;
                f.estimate += _mul(coef[i],r);
                int256 centered = r-f.mean[a][k];
                f.variance[a][k] += _mul(centered,centered);
                u[i] = _mul(coef[i],centered);
            }
        }
        for (uint256 a=0; a<2; a++) {
            for (uint256 k=0; k<2; k++) {
                int256 emp = f.variance[a][k]/(f.n[a][k]-1);
                int256 v = (emp+t.protocol.sigma2[k])/2;
                f.scale[a][k] = int256(_sqrt(uint256(v)*uint256(S)));
            }
        }
        for (uint256 i=0; i<ps.length; i++) {
            cs[i] = _mul(coef[i],f.scale[ps[i].arm][ps[i].subgroup]);
        }

        int256 families = 0;
        int256 empV = 0;
        int256 sumSquares = 0;
        int256 familySquares = 0;
        for (uint256 i=0; i<ps.length; i++) {
            sumSquares += _mul(cs[i],cs[i]);
            bool first = true;
            for (uint256 j=0; j<i; j++) {
                if (ps[j].familyId == ps[i].familyId) { first=false; break; }
            }
            if (first) {
                families++;
                int256 fu = 0;
                int256 fc = 0;
                for (uint256 j=i; j<ps.length; j++) {
                    if (ps[j].familyId == ps[i].familyId) {
                        fu += u[j];
                        fc += cs[j];
                    }
                }
                empV += _mul(fu,fu);
                familySquares += _mul(fc,fc);
            }
        }
        empV = families > 1 ? empV*families/(families-1) : int256(0);
        int256 rho = t.protocol.rho;
        int256 calV = _mul(S-rho,sumSquares)+_mul(rho,familySquares);
        t.estimate = f.estimate;
        t.variance = (empV+calV)/2+f.extra;
        if (t.variance < 1) t.variance = 1;
        // Two-sided normal test at 5%; avoid rounding by comparing squared values.
        int256 critical2 = _mul(196*S/100,196*S/100);
        t.significant = _mul(t.estimate,t.estimate) > _mul(critical2,t.variance);
        _set(id,State.Finalized);
        emit TrialFinalized(id,t.estimate,t.variance,t.significant);
    }

    function abortTrial(uint256 id) external {
        Trial storage t = trials[id];
        require(t.state != State.None && t.state != State.Finalized && t.state != State.Aborted, "abort state");
        bool timeout = (t.state == State.Committing || t.state == State.Revealing) && block.timestamp > t.deadline;
        require(msg.sender == ethics || timeout, "abort permission");
        _set(id,State.Aborted);
    }

    function getWeights(uint256 id) external view returns (int256[2] memory initialWeights, int256[2] memory weights) {
        return (trials[id].initialWeights, trials[id].weights);
    }

    function patientCount(uint256 id) external view returns (uint256) {
        return patients[id].length;
    }
}
