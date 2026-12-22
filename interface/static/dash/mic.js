// The open microphone of a conversation. It has its own audio context: pausing the reply stops the other one.
const FIRST_MS = 4000;      // a stuck audio device gives no error and no sound: without this the page would say it listens
export async function openMic(onFrame, onLost) {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error('The microphone needs the https address.');
  // echo cancellation is on, unlike in a recording: this microphone is open while the loudspeakers talk
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false } });
  let ctx = null, over = false, heard, timer; const first = new Promise((yes, no) => { heard = yes; timer = setTimeout(() => no(new Error('The microphone is open but gives no sound. Check the sound devices of this computer.')), FIRST_MS); }); first.catch(() => {});
  const close = () => { if (over) return; over = true; clearTimeout(timer); stream.getTracks().forEach((t) => t.stop()); ctx?.close().catch(() => {}); };
  try {
    ctx = new AudioContext(); await ctx.audioWorklet.addModule('/static/dash/mic-worklet.js?v=1'); if (ctx.state !== 'running') ctx.resume().catch(() => {});
    const src = ctx.createMediaStreamSource(stream), tap = new AudioWorkletNode(ctx, 'ghost-mic');
    tap.port.onmessage = (e) => { if (over) return; clearTimeout(timer); heard(); onFrame(e.data, ctx.sampleRate); };
    src.connect(tap); tap.connect(ctx.destination);      // the worklet writes nothing there: a node that leads nowhere is not run by every browser
    const lost = () => { if (!over) { close(); onLost(); } };
    for (const t of stream.getAudioTracks()) t.addEventListener('ended', lost);            // unplugged, or the permission was taken back
    ctx.addEventListener('statechange', () => { if (!over && ctx.state !== 'running') ctx.resume().catch(() => {}); });
    await first;
  } catch (e) { close(); throw e; }
  return { close, name: (stream.getAudioTracks()[0]?.label || '').replace(/ \([0-9a-f]{4}:[0-9a-f]{4}\)$|^Default - /gi, '') };
}
