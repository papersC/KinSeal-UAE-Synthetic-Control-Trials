const fs = require('fs');
const {execFileSync}=require('child_process');
const path = require('path');
const assert = require('assert');
const root = path.resolve(__dirname,'..');

function load(name) {
  try { return require(name); }
  catch (e) {
    if (e.code !== 'MODULE_NOT_FOUND') throw e;
    return require(path.join(root,'.tools','evm','node_modules',name));
  }
}
const ganache = load('ganache');
const {ethers} = load('ethers');
const artifact = JSON.parse(fs.readFileSync(path.join(root,'contracts/build/KinSeal.json'),'utf8'));
const S = 1_000_000_000n;
const fixed = x => BigInt(Math.round(x*1e9));
const num = x => Number(x)/1e9;
const h = x => ethers.keccak256(ethers.toUtf8Bytes(String(x)));

const tests=[];
const gas={};
function recordGas(label,receipt) {
  if(!gas[label]) gas[label]=[];
  gas[label].push(Number(receipt.gasUsed));
}
async function tx(label,promise) {
  const t=await promise;
  const r=await t.wait();
  assert.equal(r.status,1);
  recordGas(label,r);
  return r;
}
async function test(name,fn) {
  try {
    await fn();
    tests.push({name,passed:true});
    console.log('PASS',name);
  } catch(e) {
    tests.push({name,passed:false,error:String(e)});
    console.error('FAIL',name,e);
    throw e;
  }
}
async function rejects(promise,reason) {
  let failed=false;
  try { const p=await promise; if(p && p.wait) await p.wait(); }
  catch(e) {
    failed=true;
    const msg=[e.reason,e.shortMessage,e.message,e.info && e.info.error && e.info.error.message].filter(Boolean).join(' ');
    if(reason && !msg.includes(reason)) throw new Error('Expected rejection "'+reason+'", got: '+msg);
  }
  assert(failed,'Expected transaction to revert: '+reason);
}

async function main() {
  const provider=new ethers.BrowserProvider(ganache.provider({
    logging:{quiet:true}, chain:{chainId:1337,hardfork:'shanghai'},
    miner:{gasLimit:100000000}, wallet:{totalAccounts:12}
  }),undefined,{cacheTimeout:-1});
  provider.pollingInterval=10;

  const signers=[];
  for(let i=0;i<12;i++) signers.push(await provider.getSigner(i));
  const [admin,ethics,sponsor,hosp1,hosp2,aud1,aud2,com1,com2,com3,outsider]=signers;
  const committee=[com1,com2,com3];
  const addr=async s=>await s.getAddress();
  const factory=new ethers.ContractFactory(artifact.abi,artifact.bytecode,admin);
  const deployed=await factory.deploy(await addr(ethics),
    await Promise.all(committee.map(addr)),
    [await addr(hosp1),await addr(hosp2)],
    [await addr(aud1),await addr(aud2)]);
  recordGas('deploy',await deployed.deploymentTransaction().wait());
  const c=deployed;
  const chainId=(await provider.getNetwork()).chainId;
  const contractAddress=await c.getAddress();

  const cases=JSON.parse(fs.readFileSync(path.join(root,'results/integration_cases.json'),'utf8'));
  const integration=[];

  function protocol(cal,hashes=null) {
    return {
      modelHash:hashes?hashes.modelHash:h('model'),
      generationHash:hashes?hashes.generationHash:h('generation'),
      analysisHash:hashes?hashes.analysisHash:h('analysis'),
      historicalHash:hashes?hashes.historicalHash:h('historical'),
      sigma2:cal.sigma2.map(fixed),rho:fixed(cal.rho)
    };
  }
  async function create(cal,approve=true,hashes=null) {
    const id=Number(await c.trialCount())+1;
    await tx('propose',c.connect(sponsor).propose(protocol(cal,hashes)));
    await tx('registerHistorical_2',c.connect(sponsor).registerHistorical(id,
      [h('hist-p1'),h('hist-p2')], [h('hist-f1'),h('hist-f2')]));
    if(approve) {
      const ph=(await c.trials(id)).protocolHash;
      await tx('approve_ethics',c.connect(ethics).approve(id,ph));
      await tx('approve_hospital',c.connect(hosp1).approve(id,ph));
      await tx('approve_hospital',c.connect(hosp2).approve(id,ph));
      await tx('openEnrollment',c.openEnrollment(id));
    }
    return id;
  }

  function hospitalIndex(i) {
    return i<64 ? Math.floor(i/16)%2 : Math.floor((i-64)/4)%2;
  }
  async function enroll(id,data,start,end) {
    const size=start===0?16:4;
    for(let begin=start;begin<end;begin+=size) {
      const ps=[],fs=[],gs=[];
      for(let i=begin;i<begin+size;i++) {
        ps.push(h(id+'-patient-'+i));
        fs.push(h(id+'-family-'+data.fam[i]));
        gs.push(data.g[i]);
      }
      await tx(start===0?'enroll_initial_16':'enroll_fallback_4',
        c.connect(hospitalIndex(begin)===0?hosp1:hosp2).enroll(id,ps,fs,gs));
    }
  }

  function commitment(id,who,secret) {
    return ethers.keccak256(ethers.AbiCoder.defaultAbiCoder().encode(
      ['uint256','address','uint256','address','bytes32'],[chainId,contractAddress,id,who,secret]));
  }

  async function randomize(id) {
    await tx('closeEnrollment',c.closeEnrollment(id));
    const secrets=committee.map((_,j)=>ethers.hexlify(ethers.randomBytes(32)));
    for(let j=0;j<3;j++) {
      await tx('commitRandomness',c.connect(committee[j]).commitRandomness(id,
        commitment(id,await addr(committee[j]),secrets[j])));
    }
    for(let j=0;j<3;j++) await tx('revealRandomness_'+j,c.connect(committee[j]).revealRandomness(id,secrets[j]));
  }

  function pythonGenerate(req) {
    const local=path.join(root,'.tools','venv','bin','python');
    const py=process.env.PYTHON || (fs.existsSync(local)?local:'python3');
    return JSON.parse(execFileSync(py,[path.join(root,'scripts','generate_from_chain.py')],{
      cwd:root,input:JSON.stringify(req),encoding:'utf8',
      env:{...process.env,OMP_NUM_THREADS:'1',OPENBLAS_NUM_THREADS:'1',MKL_NUM_THREADS:'1'},
      stdio:['pipe','pipe','pipe'],maxBuffer:10*1024*1024
    }));
  }

  async function generate(id,data,stage,hashes=null) {
    if(hashes) {
      const seed=await c.generationSeed(id,stage);
      const generated=pythonGenerate({dataset:data.dataset,scenario:data.scenario,stage,seed});
      data.m.splice(stage===0?0:64,stage===0?64:16,...generated.means);
    }
    const means=data.m.slice(stage===0?0:64,stage===0?64:80).map(fixed);
    const modelHash=hashes?hashes.modelHash:h('model');
    await tx('attestGeneration_first_stage'+stage,c.connect(aud1).attestGeneration(id,stage,means,modelHash));
    await tx('attestGeneration_second_stage'+stage,c.connect(aud2).attestGeneration(id,stage,means,modelHash));
  }

  async function readPatients(id) {
    const n=Number(await c.patientCount(id));
    const out=[];
    for(let i=0;i<n;i++) {
      const p=await c.patients(id,i);
      out.push({subgroup:Number(p.subgroup),arm:Number(p.arm),outcome:num(p.outcome),syntheticMean:num(p.syntheticMean)});
    }
    return out;
  }

  async function submit(id,data,indices) {
    for(let hidx=0;hidx<2;hidx++) {
      const ix=indices.filter(i=>hospitalIndex(i)===hidx);
      if(ix.length) await tx('submitOutcomes_batch',c.connect(hidx===0?hosp1:hosp2)
        .submitOutcomes(id,ix,ix.map(i=>fixed(data.y[i]))));
    }
  }

  // Build outcomes according to the actual on-chain allocation.
  // The saved experiment supplies baseline values; reconstruct arm-specific
  // potential outcomes by removing the original active treatment effect.
  function alignedData(saved,ps,start=0) {
    const data=JSON.parse(JSON.stringify(saved));
    for(let i=start;i<ps.length;i++) {
      const controlOutcome=saved.y[i]-0.5*saved.arm[i];
      data.y[i]=controlOutcome+0.5*ps[i].arm;
      data.arm[i]=ps[i].arm;
    }
    return data;
  }

  async function fullTrial(label,original,negative=false) {
    const saved=JSON.parse(JSON.stringify(original));
    [saved.dataset,saved.scenario]=label.split('/');
    const hashes=pythonGenerate({dataset:saved.dataset,scenario:saved.scenario,prepare:true});
    const id=await create(saved.cal,true,hashes);
    await enroll(id,saved,0,64);
    await randomize(id);
    await generate(id,saved,0,hashes);
    let ps=await readPatients(id);
    let data=alignedData(saved,ps);
    const initialControls=ps.map((p,i)=>p.arm===0?i:-1).filter(i=>i>=0);
    await submit(id,data,initialControls);
    await tx('assessControls',c.assessControls(id));
    let t=await c.trials(id);
    const iw=(await c.getWeights(id))[0];
    const initialWeights=[num(iw[0]),num(iw[1])];
    if(t.fallbackTriggered) {
      if(negative) {
        await test(label+': treated outcomes blocked during fallback',async()=>{
          const i=ps.findIndex(p=>p.arm===1);
          await rejects(c.connect(hospitalIndex(i)===0?hosp1:hosp2).submitOutcomes(id,[i],[fixed(data.y[i])]),'treated outcomes sealed');
        });
      }
      await enroll(id,data,64,80);
      await tx('closeFallbackEnrollment',c.closeEnrollment(id));
      await generate(id,data,1,hashes);
      saved.m=data.m.slice();
      ps=await readPatients(id);
      data=alignedData(saved,ps);
      await submit(id,data,ps.map((p,i)=>i>=64&&p.arm===0?i:-1).filter(i=>i>=0));
      await tx('closeFallback',c.closeFallback(id));
    }
    await submit(id,data,ps.map((p,i)=>p.arm===1?i:-1).filter(i=>i>=0));
    await tx(t.fallbackTriggered?'finalize_fallback_80':'finalize_initial_64',c.finalizeTrial(id));
    t=await c.trials(id);
    assert.equal(Number(t.state),11);
    const result={
      label,trialId:id,seed:t.seed,hashes,
      generationSeeds:[await c.generationSeed(id,0),await c.generationSeed(id,1)],fallback:t.fallbackTriggered,
      initialWeights,weights:(await c.getWeights(id))[1].map(num),
      estimate:num(t.estimate),variance:num(t.variance),significant:t.significant,
      cal:saved.cal,
      y:data.y.slice(0,ps.length),m:data.m.slice(0,ps.length),
      arm:ps.map(p=>p.arm),g:data.g.slice(0,ps.length),fam:data.fam.slice(0,ps.length)
    };
    integration.push(result);
    return id;
  }

  const base=cases.ihdp.concordant;
  try {
    await test('approval is required before enrollment',async()=>{
      const id=await create(base.cal,false);
      await rejects(c.openEnrollment(id),'approvals required');
      await rejects(c.connect(outsider).approve(id,(await c.trials(id)).protocolHash),'approver');
      await rejects(c.connect(ethics).approve(id,h('wrong')),'protocol mismatch');
    });

    await test('historical overlap, duplicate patients, and unauthorized enrollment are rejected',async()=>{
      const id=await create(base.cal);
      await rejects(c.connect(outsider).enroll(id,[h('x')],[h('f')],[0]),'hospital');
      await rejects(c.connect(hosp1).enroll(id,[h('hist-p1')],[h('new-f')],[0]),'duplicate patient');
      await rejects(c.connect(hosp1).enroll(id,[h('new-p')],[h('hist-f1')],[0]),'historical family overlap');
      await c.connect(hosp1).enroll(id,[h('new-p')],[h('new-f')],[0]).then(t=>t.wait());
      await rejects(c.connect(hosp2).enroll(id,[h('new-p')],[h('new-f')],[0]),'duplicate patient');
      await rejects(c.closeEnrollment(id),'incomplete cohort');
      await rejects(c.connect(sponsor).registerHistorical(id,[h('a')],[h('b')]),'historical state');
    });

    await test('randomness requires all commitments and valid independent reveals',async()=>{
      const id=await create(base.cal);
      await enroll(id,base,0,64);
      await rejects(c.connect(com1).commitRandomness(id,h('early')),'commit state');
      await c.closeEnrollment(id).then(t=>t.wait());
      await rejects(c.connect(hosp1).enroll(id,[h('late')],[h('late-f')],[0]),'enrollment state');
      await rejects(c.connect(sponsor).commitRandomness(id,h('sponsor')),'committer');
      const secret=h('secret');
      await c.connect(com1).commitRandomness(id,commitment(id,await addr(com1),secret)).then(t=>t.wait());
      await rejects(c.connect(com1).revealRandomness(id,secret),'reveal state');
      for(const member of [com2,com3]) {
        await c.connect(member).commitRandomness(id,commitment(id,await addr(member),secret)).then(t=>t.wait());
      }
      await rejects(c.connect(com1).revealRandomness(id,h('wrong')),'bad reveal');
            for(const member of committee) {
                try {
          const rr=await c.connect(member).revealRandomness(id,secret,{gasLimit:10000000});
          await rr.wait();
        } catch(err) {
                    throw err;
        }
      }
      const ps=await readPatients(id);
      for(const k of [0,1]) assert.equal(ps.filter(p=>p.subgroup===k&&p.arm===0).length,8);

      await rejects(c.connect(sponsor).attestGeneration(id,0,base.m.slice(0,64).map(fixed),h('model')),'auditor');
      await rejects(c.connect(aud1).attestGeneration(id,0,base.m.slice(0,64).map(fixed),h('other-model')),'model mismatch');
      const means=base.m.slice(0,64).map(fixed);
      await c.connect(aud1).attestGeneration(id,0,means,h('model')).then(t=>t.wait());
      const changed=means.slice(); changed[0]+=1n;
      await rejects(c.connect(aud2).attestGeneration(id,0,changed,h('model')),'generation disagreement');
      await rejects(c.connect(aud1).attestGeneration(id,0,means,h('model')),'already attested');
      await c.connect(aud2).attestGeneration(id,0,means,h('model')).then(t=>t.wait());
      await rejects(c.connect(aud1).attestGeneration(id,0,means,h('model')),'generation state');

      const control=ps.findIndex(p=>p.arm===0);
      const treated=ps.findIndex(p=>p.arm===1);
      const owner=i=>hospitalIndex(i)===0?hosp1:hosp2;
      await rejects(c.connect(owner(treated)).submitOutcomes(id,[treated],[0]),'treated outcomes sealed');
      await rejects(c.connect(outsider).submitOutcomes(id,[control],[0]),'outcome hospital');
      await rejects(c.assessControls(id),'controls incomplete');
      await c.connect(owner(control)).submitOutcomes(id,[control],[0]).then(t=>t.wait());
      await rejects(c.connect(owner(control)).submitOutcomes(id,[control],[0]),'outcome already recorded');
      await rejects(c.finalizeTrial(id),'final state');
    });

    await test('withheld randomness aborts the trial without rerandomization',async()=>{
      const id=await create(base.cal);
      await enroll(id,base,0,64);
      await c.closeEnrollment(id).then(t=>t.wait());
      await rejects(c.connect(outsider).abortTrial(id),'abort permission');
      await provider.send('evm_increaseTime',[86401]);
      await provider.send('evm_mine',[]);
      await tx('abortTrial',c.connect(outsider).abortTrial(id));
      assert.equal(Number((await c.trials(id)).state),12);
      await rejects(c.connect(com1).commitRandomness(id,h('late')),'commit state');
    });

    for(const dataset of Object.keys(cases)) {
      for(const scenario of Object.keys(cases[dataset])) {
        await test('end-to-end '+dataset+' '+scenario,async()=>{
          await fullTrial(dataset+'/'+scenario,cases[dataset][scenario],true);
        });
      }
    }

    await test('finalized trial rejects further outcome changes and abort',async()=>{
      const id=integration[0].trialId;
      await rejects(c.connect(hosp1).submitOutcomes(id,[0],[0]),'outcome already recorded');
      await rejects(c.connect(ethics).abortTrial(id),'abort state');
      await rejects(c.finalizeTrial(id),'final state');
    });
  } finally {
    const summary={};
    for(const [k,v] of Object.entries(gas)) {
      summary[k]={count:v.length,mean:v.reduce((a,b)=>a+b,0)/v.length,min:Math.min(...v),max:Math.max(...v)};
    }
    fs.writeFileSync(path.join(root,'results/blockchain.json'),JSON.stringify({
      environment:'Ganache 7.9.2 local EVM',chainId:Number(chainId),
      solidity:'0.8.24',tests,gas:summary,integration
    },null,2));
  }
}
main().then(()=>process.exit(0)).catch(e=>{console.error(e);process.exit(1);});
