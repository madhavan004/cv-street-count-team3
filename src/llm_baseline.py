"""Part 3 - multimodal LLM baseline: ask a vision LLM the same question on frames of the clip.

Backend is picked from the environment:
  - GEMINI_API_KEY (or GOOGLE_API_KEY) set  -> Google Gemini  (pip install google-genai)
  - ANTHROPIC_API_KEY set                   -> Anthropic Claude (pip install anthropic)
Gemini model can be overridden with GEMINI_MODEL (default: auto-picked Flash model).
What matters for the grade is the comparison: error, cost, time - and the limits you observe.
"""
import base64, os, time, json, re
import cv2


def frame_to_jpg(frame, max_side=1024, quality=85):
    h, w = frame.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        frame = cv2.resize(frame, (int(w * s), int(h * s)))
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def frame_to_b64(frame, max_side=1024, quality=85):
    return base64.standard_b64encode(frame_to_jpg(frame, max_side, quality)).decode()


PROMPT = (
    "These are {n} frames sampled every {step_s:.1f} s from a fixed camera on a street corner "
    "(total {dur_s:.0f} s). Count the distinct bicycles and the distinct scooters (motorised or "
    "kick) that cross the white line, in each direction. Answer ONLY with JSON: "
    '{{"bike_dir1":int,"bike_dir2":int,"scooter_dir1":int,"scooter_dir2":int}}'
)


def backend():
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return None


def _parse(txt):
    m = re.search(r"\{.*\}", txt or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


_GEMINI_MODELS = None


def gemini_candidates(client):
    """Flash models this key can call, best first (names change over time, so ask the API)."""
    names = []
    for m in client.models.list():
        acts = getattr(m, "supported_actions", None) or []
        if "generateContent" in acts:
            names.append(m.name.replace("models/", ""))
    bad = ("image", "tts", "audio", "live", "embedding", "thinking", "exp", "native")
    flash = [n for n in names if "flash" in n and not any(b in n for b in bad)]
    def key(n):
        v = [int(x) for x in re.findall(r"\d+", n)[:2]] or [0]
        return ("preview" not in n, "lite" not in n, v)
    pool = sorted(flash, key=key, reverse=True) or names
    if not pool:
        raise RuntimeError("No Gemini model with generateContent available for this key")
    return pool[:4]


def _ask_gemini(frames, prompt, model=None, retries=4):
    global _GEMINI_MODELS
    from google import genai
    from google.genai import types
    client = genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY
    if model or os.environ.get("GEMINI_MODEL"):
        models = [model or os.environ["GEMINI_MODEL"]]
    else:
        if _GEMINI_MODELS is None:
            _GEMINI_MODELS = gemini_candidates(client)
            print("Gemini candidates:", _GEMINI_MODELS)
        models = list(_GEMINI_MODELS)
    parts = [types.Part.from_bytes(data=frame_to_jpg(f, max_side=768, quality=80), mime_type="image/jpeg") for f in frames]
    parts.append(prompt)
    last = None
    for mdl in models:
        for k in range(retries):
            try:
                t0 = time.time()
                r = client.models.generate_content(model=mdl, contents=parts)
                dt = time.time() - t0
                u = r.usage_metadata
                if _GEMINI_MODELS and _GEMINI_MODELS[0] != mdl:   # stick to the model that works
                    _GEMINI_MODELS.remove(mdl); _GEMINI_MODELS.insert(0, mdl)
                print(f"  chunk ok with {mdl} in {dt:.1f}s")
                return _parse(r.text), dt, u.prompt_token_count or 0, u.candidates_token_count or 0
            except Exception as e:
                last, msg = e, str(e)
                busy = any(x in msg for x in ("429", "RESOURCE_EXHAUSTED", "500", "503", "504", "UNAVAILABLE", "INTERNAL", "overloaded", "DEADLINE",
                                              "10053", "10054", "ReadError", "Connection", "connection", "Timeout", "timed out", "Disconnected"))
                busy = busy or type(e).__name__ in ("ReadError", "ConnectError", "ReadTimeout", "WriteError", "RemoteProtocolError")
                if not busy:
                    raise
                wait = 15 * (k + 1)
                print(f"  {mdl} busy ({msg[:40]}...), retry in {wait}s")
                time.sleep(wait)
        print(f"  giving up on {mdl}, trying next model")
    raise last


def _ask_anthropic(frames, prompt, model="claude-sonnet-5-5"):
    import anthropic
    client = anthropic.Anthropic()
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": frame_to_b64(f)}} for f in frames]
    content.append({"type": "text", "text": prompt})
    t0 = time.time()
    r = client.messages.create(model=model, max_tokens=300,
                               messages=[{"role": "user", "content": content}])
    dt = time.time() - t0
    return _parse(r.content[0].text), dt, r.usage.input_tokens, r.usage.output_tokens


def ask_llm(frames, step_s, dur_s, model=None):
    """Returns (parsed_answer_dict, seconds, input_tokens, output_tokens)."""
    prompt = PROMPT.format(n=len(frames), step_s=step_s, dur_s=dur_s)
    b = backend()
    if b == "gemini":
        return _ask_gemini(frames, prompt, model)
    if b == "anthropic":
        return _ask_anthropic(frames, prompt, model or "claude-sonnet-5-5")
    raise RuntimeError("No LLM key set: set GEMINI_API_KEY or ANTHROPIC_API_KEY")


def cost_usd(in_tok, out_tok, in_price_per_m, out_price_per_m):
    """Fill in the CURRENT prices from your provider's pricing page; do not trust memory.
    Gemini free tier -> prices 0.0 (say so in the README)."""
    return in_tok / 1e6 * in_price_per_m + out_tok / 1e6 * out_price_per_m
