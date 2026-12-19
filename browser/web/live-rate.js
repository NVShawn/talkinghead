export const MAX_LIVE_FPS=24;

// Successful track.render() times include queue.onSubmittedWorkDone(). Do not feed in
// model load, pose planning, first-use qualification, queue waits or presentation time.
export class LiveRate {
  samples=[];
  fps=MAX_LIVE_FPS;
  p90=0;
  observe(ms){
    if(!(ms>0 && Number.isFinite(ms)))return;
    this.samples.push(ms);if(this.samples.length>10)this.samples.shift();
    const sorted=[...this.samples].sort((a,b)=>a-b);
    this.p90=sorted[Math.ceil(.9*sorted.length)-1];
    const desired=Math.min(MAX_LIVE_FPS,1000/(this.p90*1.05));
    // Small jitter shouldn't continually change the cadence. Large slowdowns act
    // immediately; one fast outlier cannot outweigh a window of slower frames.
    if(this.samples.length===1 || desired===MAX_LIVE_FPS || Math.abs(desired-this.fps)>.05*this.fps)this.fps=desired;
  }
}

// Use time, not a fixed integer stride. 24 Hz chooses distinct nearest poses on the
// native 25 Hz timeline. On an overrun, aim at a future pose instead of slowing audio.
export function nextLiveFrame(mode,rate,last,elapsed,track){
  if(mode==='fixed5'){
    const pose=Math.max(last.pose+1,Math.floor(elapsed*5)+1);
    return pose<track.slots?{at:pose/5,pose}:null;
  }
  const at=Math.max(last.at+1/rate.fps,elapsed+rate.p90/1000);
  if(at>=track.audio.duration)return null;
  const pose=Math.min(track.slots-1,Math.round(at*track.poseHz));
  return pose>last.pose?{at,pose}:null;
}
