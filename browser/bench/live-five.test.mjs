import assert from 'node:assert/strict';
import test from 'node:test';
import {takeDue} from '../web/live-five.js';

const frame=slot=>({slot,at:slot,bitmap:{closed:false,close(){this.closed=true;}}});
test('live clock does not consume future frames',()=>{
  const q=[frame(0),frame(1)]; assert.equal(takeDue(q,-1),undefined); assert.equal(q.length,2);
  assert.equal(takeDue(q,0).slot,0); assert.equal(q[0].slot,1);
  assert.equal(takeDue(q,0),undefined);
});
test('a lagging display releases superseded bitmaps and shows the latest due pose',()=>{
  const a=frame(1),b=frame(2),c=frame(4), q=[a,b,c];
  assert.equal(takeDue(q,3),b); assert.equal(a.bitmap.closed,true);
  assert.equal(b.bitmap.closed,false); assert.deepEqual(q,[c]);
});
