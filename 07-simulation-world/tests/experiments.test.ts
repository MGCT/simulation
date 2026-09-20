import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createWorld, stepWorld, updateConfig } from '../src/engine';
import { sharesCheckpoint } from '../src/experiments';
test('comparison requires a shared history, not just matching seed and turn',()=>{
  const start=createWorld(42,6), checkpoint=stepWorld(start,5);
  const branch=stepWorld(updateConfig(checkpoint,{sociability:0}),3);
  assert.equal(sharesCheckpoint(checkpoint,branch),true);
  const rewindAndChange=stepWorld(updateConfig(start,{sociability:0}),8);
  assert.equal(sharesCheckpoint(checkpoint,rewindAndChange),false);
  assert.equal(sharesCheckpoint(checkpoint,stepWorld(createWorld(43,6),8)),false);
  assert.equal(sharesCheckpoint(checkpoint,start),false);
});
