import {execFileSync} from 'node:child_process'
import assert from 'node:assert/strict'
const body = Array.from({length:500},(_,i)=> (i+1)+': '+(i===411?'findme exception':'unrelated example line'))
const text = 'Read file example.md, lines 1-500\n'+body.join('\n')
const input = JSON.stringify([{text,query:'findme'},{text,query:'missingword'},{text:'short',query:'short'}])
const [hit,nohit,short] = JSON.parse(execFileSync(process.execPath,['--permission','--allow-fs-read='+process.cwd(),'exo/select.ts'],{input}))
assert(hit.candidates[0].includes(411))
assert.equal(nohit,null)
assert.equal(short,null)
console.log('upstream FTS5 selector OK')
