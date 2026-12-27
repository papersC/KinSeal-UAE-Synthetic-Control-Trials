const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'contracts/KinSeal.sol'), 'utf8');
const input = {
  language: 'Solidity',
  sources: {'KinSeal.sol': {content: source}},
  settings: {
    optimizer: {enabled: true, runs: 200},
    viaIR: true,
    outputSelection: {'*': {'*': ['abi','evm.bytecode.object','evm.deployedBytecode.object']}}
  }
};
const solc = process.env.SOLC || (fs.existsSync('/home/box/.solcx/solc-v0.8.24') ? '/home/box/.solcx/solc-v0.8.24' : 'solc');
const out = JSON.parse(execFileSync(solc, ['--standard-json'], {input: JSON.stringify(input), maxBuffer: 20*1024*1024}).toString());
for (const e of out.errors || []) console.error(e.formattedMessage);
if ((out.errors || []).some(e => e.severity === 'error')) process.exit(1);
const c = out.contracts['KinSeal.sol'].KinSeal;
fs.mkdirSync(path.join(root,'contracts/build'),{recursive:true});
fs.writeFileSync(path.join(root,'contracts/build/KinSeal.json'),JSON.stringify({
  abi:c.abi, bytecode:'0x'+c.evm.bytecode.object,
  deployedBytecode:'0x'+c.evm.deployedBytecode.object
},null,2));
console.log('Compiled KinSeal; deployed bytes:', c.evm.deployedBytecode.object.length/2);
