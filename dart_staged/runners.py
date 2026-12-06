"""Model runners. Imported only inside GPU containers (heavy deps)."""
import base64

import config as C


def _data_uri(path):
    # inline the image: avoids vLLM's local-path check failing on Modal volume mounts
    mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    with open(path, "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode()


class VLLMRunner:
    """Batched offline inference for one model. Loaded once per stage."""

    def __init__(self, cfg, media_root="/vol", max_model_len=16384):
        from vllm import LLM
        self.cfg = cfg
        kw = dict(model=cfg["model"], trust_remote_code=True, seed=C.SEED,
                  max_model_len=max_model_len, gpu_memory_utilization=0.90)
        if cfg["mode"] != "text":
            kw.update(limit_mm_per_prompt={"image": 1})
        self.llm = LLM(**kw)

    def generate(self, requests, temperature, max_tokens, repetition_penalty=None):
        from vllm import SamplingParams
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens,
                            repetition_penalty=repetition_penalty or 1.0, seed=C.SEED)
        if self.cfg["mode"] == "ovis":
            return self._ovis(requests, sp)
        convs = []
        for r in requests:
            msgs = []
            if r.get("system"):
                msgs.append({"role": "system", "content": r["system"]})
            if r.get("image"):
                content = [{"type": "image_url", "image_url": {"url": _data_uri(r["image"])}},
                           {"type": "text", "text": r["text"]}]
            else:
                content = r["text"]
            msgs.append({"role": "user", "content": content})
            convs.append(msgs)
        outs = self.llm.chat(convs, sp, use_tqdm=True)
        return [o.outputs[0].text for o in outs]

    def _ovis(self, requests, sp):
        # vLLM's Ovis example: chat template over "<image>\n{question}" + PIL image
        from PIL import Image
        tok = self.llm.get_tokenizer()
        batch = []
        for r in requests:
            text = ("<image>\n" if r.get("image") else "") + r["text"]
            prompt = tok.apply_chat_template([{"role": "user", "content": text}],
                                             tokenize=False, add_generation_prompt=True)
            item = {"prompt": prompt}
            if r.get("image"):
                item["multi_modal_data"] = {"image": Image.open(r["image"]).convert("RGB")}
            batch.append(item)
        outs = self.llm.generate(batch, sp, use_tqdm=True)
        return [o.outputs[0].text for o in outs]


def gdino_query(text):
    """'books bust' or ['books','bust'] -> 'books . bust .'"""
    parts = text if isinstance(text, list) else [text]
    parts = [str(p).strip().lower().rstrip(".") for p in parts if str(p).strip()]
    return " . ".join(parts) + " ." if parts else "object ."


def detector_text(dets):
    """[P] says detector output gets "minimal post-processing" into statements, citing an
    Appendix E prompt that the appendix does not contain; [C] passes the raw dict.
    [R] deterministic template in the grounder's style: label, count, normalised boxes."""
    if not dets:
        return "The object detector found no objects."
    parts = []
    for label, boxes in sorted(dets.items(), key=lambda kv: -len(kv[1])):
        n = len(boxes)
        bx = "; ".join(str(b) for b in boxes)
        parts.append(f"{n} {label}{'' if n == 1 else 's'} (boxes [x1, y1, x2, y2], normalised: {bx})")
    return "The object detector found " + ", ".join(parts) + "."


class LightTools:
    """YOLO11n detector, GroundingDINO grounder, SpaceLLaVA spatial expert."""

    YOLO_NAMES = None

    def __init__(self, model_dir="/vol/models"):
        import os
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        from ultralytics import YOLO
        os.makedirs(model_dir, exist_ok=True)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.yolo = YOLO(os.path.join(model_dir, C.YOLO_WEIGHTS))  # downloads if missing
        self.gproc = AutoProcessor.from_pretrained(C.GDINO_MODEL)
        self.gdino = AutoModelForZeroShotObjectDetection.from_pretrained(C.GDINO_MODEL).to(self.dev)
        self._spacellava = None
        self._hf = lambda f: hf_hub_download(C.SPACELLAVA_REPO, f, cache_dir=os.path.join(model_dir, "hf"))

    def _img(self, path):
        from PIL import Image
        return Image.open(path).convert("RGB")

    def detector(self, path):        # [C] modules/yolo.py
        image = self._img(path)
        r = self.yolo(image, verbose=False)[0]
        w, h = image.size
        out = {}
        for c, box in zip(r.boxes.cls.int().tolist(), r.boxes.xyxy.tolist()):
            b = [round(box[0] / w, 2), round(box[1] / h, 2), round(box[2] / w, 2), round(box[3] / h, 2)]
            out.setdefault(r.names[c], []).append(b)
        return detector_text(out)

    def grounder(self, path, text):  # [C] modules/groundingdino.py
        import torch
        image = self._img(path)
        # GroundingDINO expects lowercase phrases each ending in "." ("books . bust .").
        # [C] passed space-joined words; in our full A-OKVQA run that returned
        # "found nothing" on the inspected items. [R] format the query properly.
        text = (" ".join(text) if isinstance(text, list) else text) if C.LEGACY_GROUNDER else gdino_query(text)
        inputs = self.gproc(images=image, text=text, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            outputs = self.gdino(**inputs)
        res = self.gproc.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=0.3, text_threshold=0.3,
            target_sizes=[image.size[::-1]])
        # [C] read result['label'], a key HF never returns, so every call errored.
        # [R] iterate the returned labels/scores; same sentence format as the code.
        s = ""
        for r in res:
            labels = r.get("text_labels") or r.get("labels") or []
            for lab, sc in zip(labels, r["scores"].tolist()):
                s += f"The grounding expert found a {lab} with score {round(sc, 2)}. "
        return s or "The grounding expert found nothing."

    def spatial(self, path, prompt):  # [C] modules/spacellava.py
        import base64, io
        if self._spacellava is None:
            from llama_cpp import Llama
            from llama_cpp.llama_chat_format import Llava15ChatHandler
            handler = Llava15ChatHandler(clip_model_path=self._hf("mmproj-model-f16.gguf"), verbose=False)
            self._spacellava = Llama(model_path=self._hf("ggml-model-q4_0.gguf"),
                                     chat_handler=handler, n_ctx=2048, logits_all=True,
                                     n_gpu_layers=-1, seed=C.SEED, verbose=False)
        buf = io.BytesIO()
        self._img(path).save(buf, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        res = self._spacellava.create_chat_completion(
            messages=[{"role": "system", "content": "You are an assistant who perfectly describes images."},
                      {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                                   {"type": "text", "text": prompt}]}],
            temperature=C.SPATIAL_TEMPERATURE)
        return res["choices"][0]["message"]["content"].strip()
