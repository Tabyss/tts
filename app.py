import io
import json
import os
import re
import tempfile
import zipfile

import numpy as np
import soundfile as sf
import streamlit as st

SAMPLE_RATE = 24000

# Voice Kokoro per kode bahasa (https://huggingface.co/hexgrad/Kokoro-82M)
VOICES = {
    "a": ["af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky",
          "am_adam", "am_michael", "am_fenrir", "am_puck"],
    "b": ["bf_emma", "bf_isabella", "bm_george", "bm_lewis"],
    "e": ["ef_dora", "em_alex"],
    "f": ["ff_siwis"],
    "h": ["hf_alpha", "hm_omega"],
    "i": ["if_sara", "im_nicola"],
    "j": ["jf_alpha", "jm_kumo"],
    "p": ["pf_dora", "pm_alex"],
    "z": ["zf_xiaobei", "zm_yunjian"],
    # Indonesia: eksperimental (G2P espeak 'id' + voice bahasa lain)
    "id": ["ef_dora", "em_alex", "if_sara", "im_nicola"],
}

LANG_LABEL = {
    "id": "Indonesia (eksperimental, tidak didukung resmi oleh Kokoro)",
    "a": "English (US)",
    "b": "English (UK)",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "j": "Japanese",
    "p": "Portuguese (BR)",
    "z": "Mandarin",
}

LANG_CODE_JSON = {
    "id": "ind", "a": "eng", "b": "eng", "e": "spa", "f": "fra",
    "h": "hin", "i": "ita", "j": "jpn", "p": "por", "z": "zho",
    # kode Whisper
    "en": "eng", "jw": "jav", "ms": "msa",
}

# Bahasa untuk Whisper (tab 2)
STT_LANGS = {
    "id": "Indonesia",
    "en": "English",
    "jw": "Jawa",
    "ms": "Melayu",
    "auto": "Deteksi otomatis",
}

STT_MODELS = {
    "tiny": "Tiny (~75MB, cepat, kurang akurat)",
    "base": "Base (~145MB, seimbang)",
    "small": "Small (~480MB, lebih akurat)",
    "medium": "Medium (~1.5GB, paling akurat, lambat)",
}


# ---------------------------------------------------------------- TTS
@st.cache_resource(show_spinner="Memuat model Kokoro…")
def get_pipeline(lang: str):
    from kokoro import KPipeline

    if lang == "id":
        pipe = KPipeline(lang_code="e")  # base Spanish, lalu ganti G2P ke Indonesia
        from misaki import espeak

        pipe.g2p = espeak.EspeakG2P(language="id")
        return pipe
    return KPipeline(lang_code=lang)


def to_numpy(a):
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=np.float32)


def synthesize(script: str, lang: str, voice: str, speed: float, pause: float, progress):
    """Sintesis per baris. Return (audio float32, daftar unit {text,start,end})."""
    pipe = get_pipeline(lang)
    lines = [l.strip() for l in script.splitlines() if l.strip()]
    silence = np.zeros(int(SAMPLE_RATE * pause), dtype=np.float32)

    parts, units, offset = [], [], 0
    for i, line in enumerate(lines):
        chunks = [
            to_numpy(audio)
            for _, _, audio in pipe(line, voice=voice, speed=speed, split_pattern=None)
            if audio is not None
        ]
        if not chunks:
            continue
        wav = np.concatenate(chunks)
        start = offset / SAMPLE_RATE
        end = (offset + len(wav)) / SAMPLE_RATE
        units.append({"text": line, "start": start, "end": end})
        parts.append(wav)
        offset += len(wav)
        if i < len(lines) - 1 and pause > 0:
            parts.append(silence)
            offset += len(silence)
        progress.progress((i + 1) / len(lines), text=f"Baris {i + 1}/{len(lines)}")

    if not parts:
        return np.zeros(0, dtype=np.float32), []
    return np.concatenate(parts), units


# ---------------------------------------------------------------- JSON helpers
def r2(n):
    return round(float(n) * 100) / 100


def units_to_words(units):
    """Estimasi timestamp per kata secara proporsional terhadap panjang karakter."""
    words = []
    for u in units:
        toks = u["text"].split()
        if not toks:
            continue
        weights = [len(t) + 1 for t in toks]
        total = sum(weights)
        dur = u["end"] - u["start"]
        cum = 0
        for t, w in zip(toks, weights):
            s = u["start"] + dur * cum / total
            cum += w
            e = u["start"] + dur * cum / total
            words.append({"text": t, "start": s, "end": e})
    return words


def build_json(words, lang, seg_mode, with_spaces):
    groups = []
    if seg_mode == "single":
        if words:
            groups.append(words)
    else:
        cur = []
        for w in words:
            cur.append(w)
            if re.search(r"[.?!…][\"')\]]?$", w["text"]):
                groups.append(cur)
                cur = []
        if cur:
            groups.append(cur)

    segments = []
    for g in groups:
        wl = []
        for i, w in enumerate(g):
            if with_spaces and i > 0:
                ss = r2(g[i - 1]["end"])
                wl.append({"text": " ", "start_time": ss, "end_time": max(ss, r2(w["start"]))})
            wl.append({"text": w["text"], "start_time": r2(w["start"]), "end_time": r2(w["end"])})
        segments.append({
            "text": " ".join(w["text"] for w in g),
            "start_time": r2(g[0]["start"]),
            "end_time": r2(g[-1]["end"]),
            "speaker": {"id": "speaker_0", "name": "Speaker 0"},
            "words": wl,
        })
    return {"language_code": LANG_CODE_JSON.get(lang, "und"), "segments": segments}


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return s[:40] or "tts"


def build_zip(name, script, wav_bytes, data):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.wav", wav_bytes)
        z.writestr(f"{name}.json", json.dumps(data, ensure_ascii=False, indent=2))
        z.writestr(f"{name}.txt", script)
    return buf.getvalue()


# ---------------------------------------------------------------- STT (Whisper)
@st.cache_resource(show_spinner="Memuat model Whisper (unduh sekali, lalu di-cache)…")
def get_whisper(model_name: str):
    from faster_whisper import WhisperModel

    return WhisperModel(model_name, device="cpu", compute_type="int8")


def decode_audio(path: str) -> np.ndarray:
    """Decode file apa pun ke mono float32 16 kHz (tanpa faster_whisper.decode_audio)."""
    try:
        import av

        chunks = []
        with av.open(path) as container:
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            frames = list(container.decode(stream)) + [None]
            for frame in frames:
                out = resampler.resample(frame)
                if out is None:
                    continue
                if not isinstance(out, (list, tuple)):
                    out = [out]
                for f in out:
                    chunks.append(f.to_ndarray().reshape(-1))
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32) / 32768.0
    except Exception:
        # Cadangan: soundfile (wav, flac, ogg, mp3 pada libsndfile baru)
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr != 16000:
            n = int(len(mono) * 16000 / sr)
            mono = np.interp(np.linspace(0, len(mono) - 1, n), np.arange(len(mono)), mono)
        return mono.astype(np.float32)


def transcribe(data: bytes, suffix: str, model_name: str, lang: str, progress):
    """Return (teks, daftar kata {text,start,end}, durasi, kode bahasa terdeteksi)."""
    model = get_whisper(model_name)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".audio")
    try:
        tmp.write(data)
        tmp.close()
        audio = decode_audio(tmp.name)
        segments, info = model.transcribe(
            audio,
            language=None if lang == "auto" else lang,
            word_timestamps=True,
            beam_size=5,
            task="transcribe",
        )
        words, texts = [], []
        total = max(info.duration, 0.01)
        for seg in segments:  # generator: transkripsi berjalan saat di-iterasi
            texts.append(seg.text.strip())
            for w in seg.words or []:
                t = w.word.strip()
                if t:
                    words.append({"text": t, "start": w.start, "end": max(w.end, w.start)})
            progress.progress(min(seg.end / total, 1.0), text=f"Transkripsi… {seg.end:.0f}/{total:.0f} detik")
        return " ".join(texts).strip(), words, info.duration, info.language
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


# ---------------------------------------------------------------- UI
st.set_page_config(page_title="TTS & Timestamp JSON", page_icon="🎙️", layout="centered")
st.title("🎙️ TTS & Timestamp JSON")

tab_tts, tab_stt = st.tabs(["🎙️ Script → TTS + JSON", "📝 Audio → Timestamp JSON"])

# ============================ TAB 1: TTS
with tab_tts:
    st.caption("Tempel script, hasilkan suara dengan Kokoro TTS, lalu export audio + JSON dalam 1 ZIP.")

    script = st.text_area(
        "Script (satu kalimat per baris)",
        height=280,
        placeholder="Tempel script kamu di sini…",
        key="tts_script",
    )

    c1, c2 = st.columns(2)
    with c1:
        lang = st.selectbox("Bahasa", list(LANG_LABEL), format_func=lambda k: LANG_LABEL[k], key="tts_lang")
    with c2:
        voice = st.selectbox("Voice", VOICES[lang], key="tts_voice")

    c3, c4, c5 = st.columns(3)
    with c3:
        speed = st.slider("Kecepatan", 0.5, 2.0, 1.0, 0.05, key="tts_speed")
    with c4:
        pause = st.slider("Jeda antar baris (detik)", 0.0, 1.5, 0.3, 0.05, key="tts_pause")
    with c5:
        seg_mode = st.selectbox(
            "Segmen JSON",
            ["single", "line", "sentence"],
            format_func={"single": "Satu segmen", "line": "Per baris", "sentence": "Per kalimat"}.get,
            key="tts_seg",
        )

    with_spaces = st.checkbox("Sertakan entri spasi di array words", value=True, key="tts_spaces")
    name = st.text_input("Nama file", value="", placeholder="kosongkan untuk otomatis", key="tts_name")

    if lang == "id":
        st.warning(
            "Kokoro tidak mendukung bahasa Indonesia secara resmi. Mode ini memakai fonem espeak 'id' "
            "dengan voice bahasa lain, hasilnya bisa terdengar beraksen atau kurang natural."
        )

    if st.button("Generate", type="primary", disabled=not script.strip(), key="tts_go"):
        try:
            bar = st.progress(0.0, text="Memulai…")
            audio, units = synthesize(script, lang, voice, speed, pause, bar)
            bar.empty()
            if not units:
                st.error("Tidak ada audio yang dihasilkan.")
            else:
                buf = io.BytesIO()
                sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
                wav_bytes = buf.getvalue()

                words = units_to_words(units)
                if seg_mode == "line":
                    segs = []
                    for u in units:
                        sub = units_to_words([u])
                        segs.extend(build_json(sub, lang, "single", with_spaces)["segments"])
                    data = {"language_code": LANG_CODE_JSON.get(lang, "und"), "segments": segs}
                else:
                    data = build_json(words, lang, seg_mode, with_spaces)

                fname = name.strip() or slugify(script)
                st.session_state["tts_result"] = {
                    "wav": wav_bytes,
                    "data": data,
                    "zip": build_zip(fname, script, wav_bytes, data),
                    "fname": fname,
                    "duration": len(audio) / SAMPLE_RATE,
                }
        except Exception as e:
            st.error(f"Error: {e}")

    res = st.session_state.get("tts_result")
    if res:
        st.success(f"Selesai. Durasi audio {res['duration']:.1f} detik.")
        st.audio(res["wav"], format="audio/wav")
        st.subheader("Text JSON")
        st.json(res["data"], expanded=False)
        st.download_button(
            "⬇️ Download ZIP (audio + JSON + script)",
            data=res["zip"],
            file_name=f"{res['fname']}.zip",
            mime="application/zip",
            type="primary",
            key="tts_dl",
        )

# ============================ TAB 2: Audio -> Timestamp JSON
with tab_stt:
    st.caption(
        "Upload audio/video, transkripsi berjalan di komputermu (Whisper, tanpa API key), "
        "lalu export JSON dengan timestamp per kata."
    )

    up = st.file_uploader(
        "File audio/video",
        type=["mp3", "wav", "m4a", "ogg", "webm", "mp4", "flac", "aac", "mkv", "mov"],
        key="stt_file",
    )
    if up is not None:
        st.audio(up.getvalue())

    s1, s2, s3 = st.columns(3)
    with s1:
        stt_model = st.selectbox(
            "Model", list(STT_MODELS), index=1, format_func=STT_MODELS.get, key="stt_model"
        )
    with s2:
        stt_lang = st.selectbox(
            "Bahasa", list(STT_LANGS), format_func=STT_LANGS.get, key="stt_lang"
        )
    with s3:
        stt_seg = st.selectbox(
            "Pembagian segmen",
            ["single", "sentence"],
            format_func={"single": "Satu segmen", "sentence": "Per kalimat"}.get,
            key="stt_seg",
        )

    stt_spaces = st.checkbox("Sertakan entri spasi di array words", value=True, key="stt_spaces")
    st.caption("Model diunduh sekali dari Hugging Face lalu di-cache. Setelah itu audio tidak dikirim ke mana pun.")

    if st.button("Mulai transkripsi", type="primary", disabled=up is None, key="stt_go"):
        try:
            bar = st.progress(0.0, text="Memulai…")
            suffix = os.path.splitext(up.name)[1]
            text, words, dur, det = transcribe(up.getvalue(), suffix, stt_model, stt_lang, bar)
            bar.empty()
            data = build_json(words, det, stt_seg, stt_spaces)
            st.session_state["stt_counter"] = st.session_state.get("stt_counter", 0) + 1
            st.session_state["stt_result"] = {
                "id": st.session_state["stt_counter"],
                "text": " ".join(w["text"] for w in words) or text,
                "data": data,
                "duration": dur,
                "fname": os.path.splitext(up.name)[0],
            }
        except Exception as e:
            st.error(f"Error: {e}")

    sres = st.session_state.get("stt_result")
    if sres:
        st.success(f"Selesai. Durasi audio {sres['duration']:.1f} detik.")
        st.subheader("Teks")
        st.text_area("Hasil transkripsi", sres["text"] or "(Tidak ada suara terdeteksi)", height=140, key=f"stt_text_out_{sres['id']}")
        st.subheader("JSON")
        st.json(sres["data"], expanded=False)
        st.download_button(
            "⬇️ Download JSON",
            data=json.dumps(sres["data"], ensure_ascii=False, indent=2),
            file_name=f"{sres['fname']}.json",
            mime="application/json",
            type="primary",
            key="stt_dl",
        )