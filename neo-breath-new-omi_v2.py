# neobreath_full_omi_all.py
# NeoBreath — FULL demo: Image + Audio (upload) + Few-shot ML + Realtime First‑Cry + Omi Voice Coach
# - Keeps ALL original features from neobreath_full.py
# - Adds: Omi realtime voice commands + optional local TTS + realtime first‑cry detector
# Not medical advice / not a medical device.

import io, os, re, json, time, queue, math, asyncio, threading
from datetime import datetime
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import cv2
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------- Optional deps ----------
try:
    import sounddevice as sd
    _HAS_SD = True
except Exception:
    _HAS_SD = False

try:
    import websockets
    _HAS_WS = True
except Exception:
    _HAS_WS = False

try:
    import pyttsx3
    _TTS = pyttsx3.init()
    def speak_async(text: str):
        def _run():
            try: _TTS.say(text); _TTS.runAndWait()
            except Exception: pass
        threading.Thread(target=_run, daemon=True).start()
except Exception:
    def speak_async(text: str):
        pass

OMI_WS = os.getenv("OMI_WS", "wss://api.omiapi.com/listen")
OMI_API_KEY = os.getenv("OMI_API_KEY", "")

# ---------- Omi mic client ----------
class MiniOmi:
    def __init__(self, ws_url, api_key="", sr=16000, chunk_ms=250):
        self.ws_url, self.api_key = ws_url, api_key
        self.sr = sr; self.block = int(sr*chunk_ms/1000)
        self.tx, self.rx = queue.Queue(20), queue.Queue(200)
        self.stop = threading.Event(); self.t=None; self.stream=None
    def _cb(self, indata, frames, t, status):
        pcm16 = (np.clip(indata[:,0], -1, 1)*32767).astype(np.int16)
        if self.tx.full():
            try: self.tx.get_nowait()
            except: pass
        self.tx.put_nowait(pcm16)
    async def _ws(self):
        hdrs = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            async with websockets.connect(self.ws_url, ping_interval=20, ping_timeout=20, max_size=2**23, extra_headers=hdrs) as ws:
                async def sender():
                    while not self.stop.is_set():
                        try: await ws.send(self.tx.get(timeout=0.5).tobytes())
                        except queue.Empty: pass
                async def receiver():
                    while not self.stop.is_set():
                        msg = await ws.recv()
                        if isinstance(msg,(bytes,bytearray)): msg=msg.decode("utf-8","ignore")
                        try:
                            data=json.loads(msg)
                            for s in data.get("segments",[]):
                                t=(s.get("text") or "").strip()
                                if t:
                                    if self.rx.full():
                                        try: self.rx.get_nowait()
                                        except: pass
                                    self.rx.put_nowait(t)
                        except Exception: pass
                await asyncio.gather(sender(), receiver())
        except Exception: pass
    def start(self):
        if self.t or not _HAS_SD or not _HAS_WS: return
        self.stop.clear()
        self.stream = sd.InputStream(samplerate=self.sr, channels=1, dtype="float32", blocksize=self.block, callback=self._cb)
        self.stream.start()
        self.t = threading.Thread(target=lambda: asyncio.run(self._ws()), daemon=True); self.t.start()
    def halt(self):
        self.stop.set()
        try:
            if self.stream: self.stream.stop(); self.stream.close()
        except Exception: pass
        self.t=None
    def poll(self, n=50):
        out=[]
        for _ in range(n):
            try: out.append(self.rx.get_nowait())
            except queue.Empty: break
        return out

# ---------- Realtime first‑cry detector (local, offline) ----------
class CryWatcher:
    def __init__(self, sr=16000, win_ms=300, consec_needed=5, rms_thr=0.012, zcr_thr=0.03):
        self.sr=sr; self.block=int(sr*win_ms/1000)
        self.consec_needed=consec_needed; self.rms_thr=rms_thr; self.zcr_thr=zcr_thr
        self._ok=_HAS_SD; self._stream=None; self._count=0
        self.first_cry_ts=None; self.running=False
    def _is_cry(self, x):
        if x.ndim>1: x=x[:,0]
        x=x.astype(np.float32)
        rms=float(np.sqrt(np.mean(x**2)))
        zcr=float(np.mean((x[:-1]*x[1:])<0)) if len(x)>1 else 0.0
        return rms>=self.rms_thr and zcr>=self.zcr_thr
    def _cb(self, indata, frames, t, status):
        if self.first_cry_ts is not None: return
        try:
            if self._is_cry(indata):
                self._count+=1
                if self._count>=self.consec_needed:
                    self.first_cry_ts=time.time()
            else:
                self._count=max(0, self._count-1)
        except Exception: pass
    def start(self):
        if not self._ok or self.running: return
        self.first_cry_ts=None; self._count=0
        self._stream=sd.InputStream(samplerate=self.sr, channels=1, dtype="float32", blocksize=self.block, callback=self._cb)
        self._stream.start(); self.running=True
    def stop(self):
        if self._stream:
            try: self._stream.stop(); self._stream.close()
            except Exception: pass
        self._stream=None; self.running=False

# ---------- Streamlit state ----------
st.set_page_config(page_title="NeoBreath – Full + Omi", page_icon="👶", layout="centered")

st.title("👶 NeoBreath — with Omi Realtime")
st.caption("Image & audio assists + few‑shot ML + realtime first‑cry + Omi voice coach. For research/education only.")
st.write("---")

def ss_init():
    ss=st.session_state
    ss.setdefault("case_log", [])
    ss.setdefault("img_samples_X", []); ss.setdefault("img_samples_y", []); ss.setdefault("img_model", None)
    ss.setdefault("aud_samples_X", []); ss.setdefault("aud_samples_y", []); ss.setdefault("aud_model", None)
    ss.setdefault("omi", None); ss.setdefault("omi_log", []); ss.setdefault("coach_log", [])
    ss.setdefault("first_cry_ts", None); ss.setdefault("case_id", f"NB-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    ss.setdefault("crywatch", CryWatcher())
    # Assessment defaults
    ss.setdefault("Crying within 30 sec?", "Yes")
    ss.setdefault("Skin color", "Pink")
    ss.setdefault("Visible chest movement?", "Yes")
    ss.setdefault("Any body movement?", "Yes")
    ss.setdefault("Heart Rate (bpm)", 120)
    ss.setdefault("Time to first cry (sec)", 20)
ss_init()

# ---------- Image features ----------

def center_crop_rgb(rgb: np.ndarray, frac=0.5):
    h,w,_=rgb.shape; ch,cw=int(h*frac),int(w*frac)
    y1,y2=(h-ch)//2,(h+ch)//2; x1,x2=(w-cw)//2,(w+cw)//2
    return rgb[y1:y2,x1:x2]

def image_features(pil_img: Image.Image):
    rgb=np.array(pil_img.convert("RGB")); crop=center_crop_rgb(rgb,0.5)
    bgr=cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
    hsv=cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); lab=cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    H,S,V=cv2.split(hsv); Lc,ac,bc=cv2.split(lab)
    mask=(S>5)&(V>30); mask=mask if mask.sum()>=100 else np.ones_like(S,dtype=bool)
    feats=[]
    for ch in (H,S,V,Lc,ac,bc):
        vals=ch[mask].astype(np.float32); feats.extend([float(vals.mean()), float(vals.std())])
    return np.array(feats,dtype=np.float32), Image.fromarray(crop)

def image_rule_label(feats):
    mean_H,_,mean_S,_,mean_V,_,_,_,_,_,mean_b,_=feats
    is_blue=(90<=mean_H<=130) and (mean_S>40)
    is_yellow=(mean_b>20) and (mean_S>30) and (mean_V>80)
    is_pale=(mean_S<35) and (mean_V>150)
    return "Blue" if is_blue else "Yellow" if is_yellow else "Pale" if is_pale else "Pink"

# ---------- Audio features (upload) ----------

def audio_features(wav_bytes):
    try: data,sr=sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    except Exception: return None
    mono=data.mean(axis=1); 
    if mono.size<2: return None
    thr=0.003; nz=np.where(np.abs(mono)>thr)[0]
    if nz.size>10: mono=mono[nz[0]:nz[-1]+1]
    dur=len(mono)/sr; rms=float(np.sqrt(np.mean(mono**2)))
    zcr=float(np.mean((mono[:-1]*mono[1:])<0))
    win=np.hanning(len(mono)) if len(mono)>1024 else np.ones_like(mono)
    X=np.abs(np.fft.rfft(mono*win)); freqs=np.fft.rfftfreq(len(mono),1.0/sr)
    centroid=float((freqs*X).sum()/(X.sum()+1e-9))
    return np.array([dur,rms,zcr,centroid],dtype=np.float32)

def audio_rule_label(feats):
    dur,rms,zcr,centroid=feats
    return "Cry" if (rms>0.01 and zcr>0.03 and dur>=1.5) else "No-Cry"

# ---------- INTENT PARSER (OMI) ----------
INTENT_HELP=("Say: 'baby is crying now', 'baby not breathing', 'movement no', 'color yellow', 'heart rate 120', 'mark first cry', 'start apgar'.")

def parse_omi_intent(text:str):
    t=text.lower().strip(); updates={}; coach=[]
    if re.search(r"\bbaby\s+is\s+crying\b|\bcrying\s+now\b|\bcry\s+yes\b", t):
        updates["Crying within 30 sec?"]="Yes"
        if st.session_state.get("first_cry_ts") is None:
            st.session_state.first_cry_ts=time.time(); updates["Time to first cry (sec)"]=0
        coach.append("Crying confirmed.")
    if re.search(r"\bno\s+cry|not\s+crying|cry\s+no\b", t):
        updates["Crying within 30 sec?"]="No"; coach.append("No cry reported. Prepare stimulation.")
    if re.search(r"not\s+breathing|no\s+breath|apnea", t):
        updates["Visible chest movement?"]="No"; coach+=["Begin stimulation: rub back, flick soles.","Keep warm.","Prepare bag‑mask ventilation if no response."]
    if re.search(r"breathing\s+now|breathing\s+yes", t): updates["Visible chest movement?"]="Yes"
    if re.search(r"no\s+movement|not\s+moving", t): updates["Any body movement?"]="No"
    if re.search(r"movement\s+yes|moving\s+now", t): updates["Any body movement?"]="Yes"
    for c in ["pink","blue","yellow","pale"]:
        if re.search(rf"\bcolor\s+{c}\b|\blooks\s+{c}\b", t):
            updates["Skin color"]=c.capitalize()
            if c=="blue": coach.append("Possible cyanosis — ensure warmth and airway.")
            if c=="yellow": coach.append("Jaundice suspected — continue assessment.")
            if c=="pale": coach.append("Pallor — assess perfusion/CRT.")
    m=re.search(r"heart\s*rate\s*(is|=)?\s*(\d{2,3})", t)
    if m:
        hr=int(m.group(2)); updates["Heart Rate (bpm)"]=hr
        if hr<100: coach.append(f"Heart rate {hr}. Prepare ventilation.")
    if "mark first cry" in t or "baby cried" in t:
        updates["Crying within 30 sec?"]="Yes"
        if st.session_state.get("first_cry_ts") is None:
            st.session_state.first_cry_ts=time.time(); updates["Time to first cry (sec)"]=0
        coach.append("First cry marked.")
    if "start apgar" in t:
        st.session_state["apgar_start"]=time.time(); coach.append("APGAR timer started.")
    return updates, coach

def apply_updates_and_coach(updates, coach_lines, speak=True):
    for k,v in updates.items(): st.session_state[k]=v
    if st.session_state.get("first_cry_ts") is not None and st.session_state.get("Time to first cry (sec)",0)==0:
        st.session_state["Time to first cry (sec)"]=min(int(time.time()-st.session_state.first_cry_ts),180)
    if coach_lines:
        msg=" ".join(coach_lines); st.session_state.coach_log.append({"t": datetime.utcnow().isoformat(timespec="seconds"), "msg": msg})
        if speak: speak_async(msg)

# =================== UI ===================
# IMAGE ASSIST
st.header("📷 Skin Color Assist (Image)")
img_in=st.file_uploader("Upload a newborn photo (JPG/PNG). Frame face/torso if possible.", type=["jpg","jpeg","png"])
img_label_pred=None
if img_in:
    pil=Image.open(img_in); feats,preview=image_features(pil)
    st.image(preview, caption="Center crop analyzed", use_container_width=True)
    if st.session_state.img_model is not None:
        pred_idx=int(st.session_state.img_model.predict(feats.reshape(1,-1))[0]); classes=["Pink","Blue","Yellow","Pale"]
        img_label_pred=classes[pred_idx]; st.success(f"ML prediction: **{img_label_pred}**")
    else:
        img_label_pred=image_rule_label(feats); st.info(f"Heuristic suggestion: **{img_label_pred}** (train ML below to override)")

with st.expander("🤖 Train Image Classifier (few‑shot)"):
    c1,c2,c3=st.columns(3)
    with c1:
        lbl=st.selectbox("Label this uploaded image as:", ["—","Pink","Blue","Yellow","Pale"]) 
        if img_in and lbl!="—" and st.button("➕ Add image sample"):
            st.session_state.img_samples_X.append(feats); st.session_state.img_samples_y.append(lbl); st.success(f"Added sample: {lbl}")
    with c2:
        if st.button("🧹 Clear image dataset"):
            st.session_state.img_samples_X, st.session_state.img_samples_y=[],[]; st.session_state.img_model=None; st.warning("Image dataset cleared.")
    with c3:
        if st.session_state.img_samples_X:
            X=np.vstack(st.session_state.img_samples_X); y_str=np.array(st.session_state.img_samples_y); classes=["Pink","Blue","Yellow","Pale"]; y=np.array([classes.index(s) for s in y_str])
            try:
                Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.3,random_state=0); model=LogisticRegression(max_iter=2000).fit(Xtr,ytr); acc=accuracy_score(yte, model.predict(Xte)); st.info(f"Test accuracy (demo): {acc:.2f}")
            except Exception:
                model=LogisticRegression(max_iter=2000).fit(X,y); st.caption("Not enough samples for split — trained on all data.")
            st.session_state.img_model=model; st.success("✅ Image model trained!")

st.write("---")

# AUDIO ASSIST (UPLOAD) — ORIGINAL FEATURE
st.header("🎙️ Cry Detection (Audio upload)")
aud_in=st.file_uploader("Upload a short audio of the newborn (WAV/OGG recommended)", type=["wav","ogg"])
aud_label_pred=None; aud_feats=None
if aud_in:
    wav_bytes=aud_in.read(); aud_feats=audio_features(wav_bytes)
    if aud_feats is None:
        st.error("Could not read audio. Please upload WAV/OGG.")
    else:
        if st.session_state.aud_model is not None:
            proba=float(st.session_state.aud_model.predict_proba(aud_feats.reshape(1,-1))[0,1]); aud_label_pred="Cry" if proba>=0.5 else "No-Cry"; st.success(f"ML prediction: **{aud_label_pred}** (p={proba:.2f})")
        else:
            aud_label_pred=audio_rule_label(aud_feats); st.info(f"Heuristic suggestion: **{aud_label_pred}** (train ML below to override)")

with st.expander("🤖 Train Audio Classifier (few‑shot)"):
    c1,c2,c3=st.columns(3)
    with c1:
        lbl=st.selectbox("Label uploaded clip:", ["—","Cry","No-Cry"]) 
        if aud_in and aud_feats is not None and lbl!="—" and st.button("➕ Add audio sample"):
            st.session_state.aud_samples_X.append(aud_feats); st.session_state.aud_samples_y.append(1 if lbl=="Cry" else 0); st.success(f"Added sample: {lbl}")
    with c2:
        if st.button("🧹 Clear audio dataset"):
            st.session_state.aud_samples_X, st.session_state.aud_samples_y=[],[]; st.session_state.aud_model=None; st.warning("Audio dataset cleared.")
    with c3:
        if st.session_state.aud_samples_X:
            X=np.vstack(st.session_state.aud_samples_X); y=np.array(st.session_state.aud_samples_y)
            try:
                Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.3,random_state=0); model=LogisticRegression(max_iter=1000).fit(Xtr,ytr); acc=accuracy_score(yte, model.predict(Xte)); st.info(f"Test accuracy (demo): {acc:.2f}")
            except Exception:
                model=LogisticRegression(max_iter=1000).fit(X,y); st.caption("Not enough samples — trained on all data.")
            st.session_state.aud_model=model; st.success("✅ Audio model trained!")

st.write("---")

# REALTIME FIRST‑CRY (LOCAL)
st.header("⏱️ Realtime First‑Cry Detector (mic)")
cw=st.session_state.crywatch
c1,c2,c3,c4=st.columns(4)
with c1: cw.rms_thr=st.slider("Sensitivity (RMS)",0.005,0.04,cw.rms_thr,0.001)
with c2: cw.zcr_thr=st.slider("Voicing (ZCR)",0.01,0.08,cw.zcr_thr,0.001)
with c3: cw.consec_needed=st.slider("Hold windows",2,10,cw.consec_needed,1)
with c4:
    sel=st.selectbox("Window (ms)",[200,300,400], index=[200,300,400].index(int(cw.block*1000/cw.sr)))
    if int(sel)!=int(cw.block*1000/cw.sr): cw.block=int(cw.sr*int(sel)/1000)
if not _HAS_SD:
    st.error("Install sounddevice to use the mic: pip install sounddevice")
else:
    a,b=st.columns(2)
    with a:
        if not cw.running and st.button("Start cry detector"): cw.start(); st.success("Listening for first cry…")
    with b:
        if cw.running and st.button("Stop cry detector"): cw.stop(); st.info("Stopped.")
status = "🟢 Listening…" if cw.running and cw.first_cry_ts is None else "✅ First cry detected" if cw.first_cry_ts else "⏸️ Idle"
st.info(status)
if cw.running and cw.first_cry_ts is None:
    st.caption(f"Windows toward trigger: {cw._count} / {cw.consec_needed}")
# Stamp cry time
if cw.first_cry_ts and st.session_state.get("Time to first cry (sec)",0)==0:
    st.session_state["Crying within 30 sec?"]="Yes"
    st.session_state.first_cry_ts=cw.first_cry_ts
    st.session_state["Time to first cry (sec)"]=min(int(time.time()-cw.first_cry_ts),180)

st.write("---")

# OMI REALTIME VOICE COACH
st.header("🗣️ Omi Realtime (hands‑free coach)")
use_cmds=st.toggle("Apply voice commands", True, help=INTENT_HELP)
voice_feedback=st.toggle("Speak guidance aloud (TTS)", True)
A,B=st.columns(2)
with A:
    if st.session_state.omi is None:
        if st.button("Start Omi mic"):
            if not _HAS_WS: st.error("Install websockets: pip install websockets")
            elif not _HAS_SD: st.error("Install sounddevice: pip install sounddevice")
            else:
                st.session_state.omi=MiniOmi(OMI_WS, OMI_API_KEY); st.session_state.omi.start(); st.success("Listening…")
    else:
        if st.button("Stop Omi mic"):
            st.session_state.omi.halt(); st.session_state.omi=None; st.info("Stopped.")
with B:
    typed=st.text_input("Type to simulate a voice command", placeholder="baby not breathing")
    if st.button("Apply typed command") and typed.strip():
        up,lines=parse_omi_intent(typed); apply_updates_and_coach(up,lines,speak=voice_feedback)
# Poll live
if st.session_state.omi:
    for line in st.session_state.omi.poll():
        st.session_state.omi_log.append(line)
        if use_cmds:
            up,lines=parse_omi_intent(line); apply_updates_and_coach(up,lines,speak=voice_feedback)
st.text_area("Transcript (read‑only)", "\n".join(st.session_state.omi_log[-50:]), height=140)
if st.session_state.coach_log:
    st.subheader("👩‍⚕️ Coach")
    for row in st.session_state.coach_log[-6:]: st.write(f"**{row['t']}** — {row['msg']}")

st.write("---")

# NEWBORN ASSESSMENT + RISK (original)
st.header("🩺 Newborn Assessment")
col1,col2=st.columns(2)
with col1:
    crying=st.radio("Crying within 30 sec?", ["Yes","No"], key="Crying within 30 sec?")
    color=st.radio("Skin color", ["Pink","Blue","Yellow","Pale"], key="Skin color")
with col2:
    breathing=st.radio("Visible chest movement?", ["Yes","No"], key="Visible chest movement?")
    movement=st.radio("Any body movement?", ["Yes","No"], key="Any body movement?")
    hr=st.slider("Heart Rate (bpm)", 0, 200, key="Heart Rate (bpm)")
    cry_time=st.slider("Time to first cry (sec)", 0, 180, key="Time to first cry (sec)")

st.caption("You can override any values. Voice coach & detectors only assist.")

def compute_risk(crying,breathing,color,movement,hr,cry_time):
    score=0; why=[]
    if crying=="No": score+=3; why.append("No cry within 30s")
    if breathing=="No": score+=4; why.append("No visible breathing")
    if color in ["Blue","Pale","Yellow"]: score+=2; why.append(f"Skin color: {color}")
    if movement=="No": score+=2; why.append("No body movement")
    if hr<100: score+=3; why.append(f"Low heart rate ({hr} bpm)")
    if cry_time>30: score+=2; why.append(f"Delayed first cry ({cry_time}s)")
    if score>=7 or (crying=="No" and breathing=="No"): level,badge="Critical","red"
    elif score>=3: level,badge="Caution","yellow"
    else: level,badge="Normal","green"
    return {"score":score,"level":level,"badge":badge,"why":why}

if st.button("🧠 Analyze Risk"):
    result=compute_risk(crying,breathing,color,movement,hr,cry_time)
    if result["badge"]=="red":
        st.error(f"🔴 Risk: {result['level']} (score {result['score']})")
        st.markdown("- Begin **ventilation** if trained\n- **Stimulate**: rub back, flick soles\n- **Keep warm**\n- **Escalate immediately**\n- **Reassess in 30s**")
    elif result["badge"]=="yellow":
        st.warning(f"🟡 Risk: {result['level']} (score {result['score']})")
        st.markdown("- **Stimulate** gently & clear airway\n- **Keep warm** (skin-to-skin)\n- **Reassess in 30s**")
    else:
        st.success(f"🟢 Risk: {result['level']} (score {result['score']})")
        st.markdown("- **Keep warm** & monitor\n- Initiate early breastfeeding when appropriate")
    st.session_state.case_log.append({
        "timestamp_utc": datetime.utcnow().isoformat(timespec="seconds"),
        "case_id": st.session_state.case_id,
        "crying": crying, "breathing": breathing, "color": color, "movement": movement,
        "hr": hr, "cry_time": cry_time, "risk": result["level"], "score": result["score"]
    })

st.write("---")

# HISTORY / EXPORT (original)
st.header("🗂️ Case Log")
if st.session_state.case_log:
    df=pd.DataFrame(st.session_state.case_log)
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button("⬇️ Download CSV", df.to_csv(index=False).encode("utf-8"), file_name=f"{st.session_state.case_id}_log.csv", mime="text/csv")
else:
    st.caption("No cases yet. Run an analysis to log one.")

st.caption("© NeoBreath Hackathon — All original features + Omi voice coach + local cry detector. Educational use only.")
