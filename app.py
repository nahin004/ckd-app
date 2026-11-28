# ============================================================
# Kidney health checker - Streamlit app
#   Tab 1: clinical values  -> XGBoost      (models/best_ckd_xgb_pipeline.pkl)
#   Tab 2: kidney CT image  -> EfficientNet (models/kidney_ct_efficientnet_b0.pt)
# Run:  streamlit run app.py
# ============================================================
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------
# ABOUT page settings: fill these in (empty = line is hidden)
# ------------------------------------------------------------
PROJECT_INFO = {
    "made_by": "",        # e.g. "Your name (ID 1234)"
    "supervisor": "",     # e.g. "Dr. ..."
    "institution": "",    # e.g. "Department of CSE, ... University"
    "year": "2026",
}
# Test-set results from YOUR training runs (update if you retrain)
TAB_RESULTS = {"model": "XGBoost", "accuracy": 0.854, "f1": 0.882, "roc_auc": 0.929,
               "test_rows": 2060}
CT_RESULTS = {  # by model name stored in the .pt file
    # v2 leak-free split (near-duplicate threshold 5, 258 groups), seed 42
    "efficientnet_b0": {"accuracy": 0.8129, "macro_f1": 0.736, "roc_auc": 0.931,
                        "tumor_recall": 0.35, "test_images": 2122},
    "convnext_tiny": {"accuracy": 0.7705, "macro_f1": 0.684, "roc_auc": 0.950,
                      "tumor_recall": 0.31, "test_images": 2122},
}
MODEL_DIRS = [os.path.join(HERE, "models"), HERE]   # models/ folder, or next to app.py


def find_file(names, ext):
    """First of `names` found in models/ or next to app.py; else any file with `ext`."""
    for d in MODEL_DIRS:
        for n in names:
            if os.path.exists(os.path.join(d, n)):
                return os.path.join(d, n)
    for d in MODEL_DIRS:
        others = sorted(f for f in os.listdir(d) if f.endswith(ext)) if os.path.isdir(d) else []
        if others:
            return os.path.join(d, others[0])
    return None


TAB_MODEL = find_file(["best_ckd_xgb_pipeline.pkl"], ".pkl")
CT_CANDIDATES = ["kidney_ct_efficientnet_b0.pt", "kidney_ct_convnext_tiny.pt",
                 "best_kidney_ct_cnn.pt"]


CT_MODEL = find_file(CT_CANDIDATES, ".pt")

st.set_page_config(page_title="Kidney health checker", page_icon="🩺", layout="wide")

# ------------------------------------------------------------
# Clinical features: labels, units, help (names = training names)
# ------------------------------------------------------------
FEATURE_INFO = {
    "serum_creatinine": ("Serum creatinine", "mg/dL", "Normal ≈ 0.6–1.2 mg/dL. A value in µmol/L "
                         "(e.g. 88) is converted automatically.", "number"),
    "blood_pressure": ("Blood pressure", "mmHg", "As recorded in the report", "number"),
    "albumin": ("Albumin", "", "", "number"),
    "blood_sugar": ("Blood sugar (glucose)", "mmol/L", "Fasting normal ≈ 3.9–5.6 mmol/L. "
                    "A value in mg/dL (e.g. 97) is also accepted.", "number"),
    "hemoglobin": ("Hemoglobin", "g/dL", "Normal ≈ 12–17 g/dL. A value in g/L (e.g. 135) "
                   "is converted automatically.", "number"),
    "blood_urea": ("Blood urea / BUN", "mg/dL", "Normal BUN ≈ 7–20", "number"),
    "smoking": ("Smoking", "", "", {"Unknown": None, "No": 0, "Yes (current or former)": 1}),
    "alcohol_consumption": ("Alcohol consumption", "", "0 = none, higher = more", "number"),
    "diet_salt_intake": ("Salt in diet", "", "", {"Unknown": None, "Low": 1, "Medium": 2, "High": 3}),
    "daily_hydration_l": ("Water per day", "litres", "", "number"),
}


# ------------------------------------------------------------
# Model loading (cached: loaded once per server)
# ------------------------------------------------------------
@st.cache_resource
def load_tabular():
    if TAB_MODEL is None:
        return None
    import sklearn.compose._column_transformer as _ct
    if not hasattr(_ct, "_RemainderColsList"):
        from collections import UserList

        class _RemainderColsList(UserList):
            pass

        _ct._RemainderColsList = _RemainderColsList
    return joblib.load(TAB_MODEL)


def build_cnn(name, n_classes):
    """Same architecture code as the training scripts."""
    if name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
        return m, m.features[-1]
    if name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_classes)
        return m, m.features[-1]
    if name == "resnet50":
        m = tvm.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m, m.layer4
    raise ValueError(f"unknown model {name}")


@st.cache_resource
def load_ct():
    if CT_MODEL is None:
        return None
    b = torch.load(CT_MODEL, map_location="cpu", weights_only=False)
    model, cam_layer = build_cnn(b["model_name"], len(b["classes"]))
    model.load_state_dict(b["state_dict"])
    model.eval()
    return {"bundle": b, "model": model, "cam_layer": cam_layer}


# ------------------------------------------------------------
# CT preprocessing: IDENTICAL to training
# ------------------------------------------------------------
def ct_preprocess(img, b):
    size = b["img_size"]
    g = img.convert("L")
    if b.get("robust", False):
        w, h = g.size
        crop = b.get("border_crop", 0.0)
        dx, dy = int(w * crop), int(h * crop)
        g = ImageOps.equalize(g.crop((dx, dy, w - dx, h - dy)))
    arr = np.asarray(g.resize((size, size), Image.BILINEAR), dtype=np.uint8)
    x = torch.from_numpy(arr.copy()).float().div(255).unsqueeze(0).expand(3, -1, -1)
    mean = torch.tensor(b["mean"]).view(3, 1, 1)
    std = torch.tensor(b["std"]).view(3, 1, 1)
    return (x - mean) / std, arr


def predict_with_gradcam(ct, img):
    b, model, layer = ct["bundle"], ct["model"], ct["cam_layer"]
    x, shown = ct_preprocess(img, b)
    store = {}

    def hook(_m, _i, out):
        store["acts"] = out
        out.register_hook(lambda g: store.__setitem__("grads", g))

    h = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            xb = x.unsqueeze(0).requires_grad_(True)
            out = model(xb)
            probs = F.softmax(out, 1)[0].detach().numpy()
            cls = int(out.argmax(1))
            model.zero_grad()
            out[0, cls].backward()
        w = store["grads"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * store["acts"]).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=shown.shape, mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        h.remove()
    return probs, cls, shown, cam


def overlay(gray, cam):
    """Red-yellow heatmap over the grayscale image (no matplotlib needed)."""
    base = np.stack([gray] * 3, -1).astype(np.float32) / 255
    heat = np.stack([np.clip(cam * 2, 0, 1), np.clip(cam * 2 - 1, 0, 1), np.zeros_like(cam)], -1)
    a = (0.55 * cam)[..., None]
    return ((1 - a) * base + a * heat).clip(0, 1)


# ------------------------------------------------------------
# Tabular helpers
# ------------------------------------------------------------
def pct(p):
    """Never claim 0% or 100%: no model is that certain."""
    return ">99%" if p >= 0.995 else "<1%" if p <= 0.005 else f"{p:.0%}"


def passthrough_matrix(pipe, X):
    """Do the 'prep' step by hand when it only passes numeric columns through."""
    prep = pipe.named_steps["prep"]
    cols = []
    for name, trans, c in prep.transformers_:
        if name == "remainder" or (isinstance(trans, str) and trans == "drop"):
            continue
        if not (isinstance(trans, str) and trans == "passthrough"):
            raise ValueError("prep step is not a plain passthrough")
        cols += list(c)
    return X[cols].to_numpy(dtype=float), cols


def tabular_predict(bundle, values):
    X = pd.DataFrame([values]).reindex(columns=bundle["features"]).astype(float)
    pipe = bundle["pipeline"]
    clf = pipe.named_steps["clf"]
    try:
        prob = float(pipe.predict_proba(X)[0, 1])
    except Exception:            # scikit-learn version mismatch -> XGBoost directly
        Xt, _ = passthrough_matrix(pipe, X)
        prob = float(clf.predict_proba(Xt)[0, 1])
    reasons = None
    try:  # per-patient contributions from XGBoost (SHAP values)
        import xgboost as xgb
        try:
            Xt, names = passthrough_matrix(pipe, X)
        except Exception:
            Xt = pipe.named_steps["prep"].transform(X)
            names = [n.split("__", 1)[-1] for n in pipe.named_steps["prep"].get_feature_names_out()]
        contrib = clf.get_booster().predict(xgb.DMatrix(np.asarray(Xt, dtype=float),
                                                        feature_names=None), pred_contribs=True)[0][:-1]
        reasons = (pd.DataFrame({"feature": names, "effect": contrib})
                   .query("effect != 0").sort_values("effect", key=abs, ascending=False))
    except Exception:
        pass
    return prob, reasons


# ============================================================
# Guidance (general education, not a prescription)
# Sources: KDIGO 2024 CKD guideline; AUA kidney-stone guideline; Bosniak classification.
# ============================================================
RISK_BANDS = [  # (upper limit, name, colour, next steps, daily rules)
    (0.30, "Low", "green",
     [
         "No urgent action needed.",
         "If you have diabetes, high blood pressure, or kidney disease in the family, "
         "get a kidney check once a year (blood creatinine/eGFR and urine albumin test).",
     ],
     [
         "Salt: under 5 g a day (about 1 teaspoon in total).",
         "Exercise: at least 150 minutes a week of moderate activity, like brisk walking.",
         "Don't smoke; keep a healthy weight.",
         "Eat plenty of vegetables, fruit, whole grains and nuts; limit processed and fast food.",
         "Drink water normally through the day.",
         "Avoid taking painkillers like ibuprofen or diclofenac often without a doctor.",
         "Check blood pressure and blood sugar at least once a year.",
     ]),
    (0.70, "Medium", "orange",
     [
         "See a doctor within the next few weeks.",
         "Get an eGFR blood test and a urine albumin-to-creatinine ratio (ACR) test; "
         "repeat them when your doctor says (CKD is confirmed only if changes last 3 months or more).",
     ],
     [
         "Salt: strictly under 5 g a day; avoid pickles, chips, instant noodles, fast food and "
         "extra salt at the table.",
         "Exercise: 150 minutes a week of moderate activity, if your doctor agrees.",
         "No smoking; limit alcohol.",
         "Check blood pressure at home every week and write it down.",
         "If you have diabetes, keep blood sugar in the range your doctor sets.",
         "Don't take ibuprofen, diclofenac, herbal medicines or supplements without asking a doctor.",
         "Don't use high-protein powders or very high-meat diets.",
         "Keep a healthy weight; eat more plant foods.",
     ]),
    (1.01, "High", "red",
     [
         "See a doctor soon, ideally a kidney specialist (nephrologist).",
         "Get an eGFR blood test and a urine ACR test to confirm and stage the disease.",
         "Take this result and all your reports to the appointment.",
     ],
     [
         "Follow your doctor's treatment plan; don't start or stop any medicine on your own.",
         "Salt: strictly under 5 g a day.",
         "Protein, potassium, phosphorus and water: eat and drink only the amounts your doctor "
         "or a kidney dietitian gives you. Don't cut or increase them on your own.",
         "No ibuprofen, diclofenac or other painkillers, herbal medicines or supplements "
         "without your kidney doctor's OK.",
         "Tell every doctor and pharmacist that you may have kidney disease (many medicine "
         "doses depend on it).",
         "Check blood pressure regularly at home; keep blood sugar controlled if diabetic.",
         "No smoking and no alcohol.",
         "Go to a hospital urgently if you have swelling of the legs or face, very little urine, "
         "shortness of breath, confusion or severe tiredness.",
     ]),
]


def parse_bp(text):
    """'130/80' -> (130, 80); '130' -> (130, None); '' -> (None, None); bad -> error."""
    import re
    t = (text or "").strip()
    if not t:
        return None, None, None
    m = re.fullmatch(r"(\d{2,3}(?:\.\d+)?)\s*(?:/\s*(\d{2,3}(?:\.\d+)?))?", t)
    if not m:
        return None, None, "Write blood pressure like 130/80, or just 130."
    sys_, dia = float(m.group(1)), (float(m.group(2)) if m.group(2) else None)
    if not 60 <= sys_ <= 260 or (dia is not None and not 30 <= dia <= 160):
        return None, None, "That blood pressure looks out of range. Check the numbers."
    if dia is not None and dia >= sys_:
        return None, None, "The first number (systolic) should be bigger than the second."
    return sys_, dia, None


UNIT_FIXES = [  # (feature, looks-like test, convert, message)
    ("serum_creatinine", lambda x: x > 20, lambda x: x / 88.4,
     "Serum creatinine {old:g} looks like µmol/L, so it was read as {new:.2f} mg/dL."),
    ("hemoglobin", lambda x: x > 25, lambda x: x / 10.0,
     "Hemoglobin {old:g} looks like g/L, so it was read as {new:.1f} g/dL."),
]


def fix_units(values):
    """Convert values that were clearly typed in another common unit. Returns messages."""
    notes = []
    bs = values.get("blood_sugar")
    if bs is not None:
        if bs < 35:
            values["blood_sugar"] = bs * 18.0
        else:
            notes.append(f"Blood sugar {bs:g} looks like mg/dL "
                         f"(= {bs / 18:.1f} mmol/L), so it was used as mg/dL.")
    for f, looks, conv, msg in UNIT_FIXES:
        v = values.get(f)
        if v is not None and looks(v):
            values[f] = conv(v)
            notes.append(msg.format(old=v, new=values[f]))
    return notes


def value_flags(v):
    """Plain-language notes for values outside typical adult ranges (only values entered)."""
    out = []
    sc, bp, bs = v.get("serum_creatinine"), v.get("blood_pressure"), v.get("blood_sugar")
    hb, bu = v.get("hemoglobin"), v.get("blood_urea")
    if sc is not None and sc > 1.3:
        out.append(("warn", f"Serum creatinine {sc:g} mg/dL is above the usual range "
                            "(about 0.6–1.3). Ask your doctor for an eGFR test."))
    if hb is not None and hb < 12:
        out.append(("warn", f"Hemoglobin {hb:g} g/dL is low (anaemia). Anaemia is common in "
                            "CKD; get it checked."))
    dia = v.get("_diastolic")
    bp_txt = f"{bp:g}/{dia:g}" if (bp is not None and dia is not None) else (f"{bp:g}" if bp else "")
    # ISH 2020: normal < 130/85, high-normal 130-139/85-89, hypertension >= 140/90.
    if bp is not None and (bp >= 140 or (dia is not None and dia >= 90)):
        out.append(("warn", f"Blood pressure {bp_txt} mmHg is high (hypertension). Get it checked "
                            "and treated; your doctor will set your target."))
    elif bp is not None and (bp >= 130 or (dia is not None and dia >= 85)):
        out.append(("info", f"Blood pressure {bp_txt} mmHg is high-normal. Less salt and more "
                            "exercise help; recheck it."))
    elif bp is not None:
        out.append(("ok", f"Blood pressure {bp_txt} mmHg is in the normal range."))
    if bs is not None and bs >= 126:
        out.append(("warn", f"Blood sugar {bs / 18:.1f} mmol/L is in the diabetes range if this "
                            "was a fasting test. Diabetes is a leading cause of CKD; see a doctor."))
    elif bs is not None and bs >= 100:
        out.append(("info", f"Blood sugar {bs / 18:.1f} mmol/L is in the pre-diabetes range if fasting."))
    if bu is not None and bu > 20:
        out.append(("info", f"Blood urea/BUN {bu:g} mg/dL is above the usual BUN range (about "
                            "7–20). It can rise with kidney problems or dehydration."))
    if v.get("smoking") == 1:
        out.append(("warn", "Smoking damages the kidneys and blood vessels. Quitting helps."))
    if v.get("diet_salt_intake") == 3:
        out.append(("warn", "High salt in your diet. Aim for under 5 g a day."))
    return out


CT_GUIDANCE = {
    "normal": ("success", [
        "The model did not find a stone, cyst or tumour in this slice.",
        "One slice can't show the whole kidney; a doctor reads the full scan.",
    ]),
    "stone": ("warning", [
        "See a urologist to confirm the stone and decide treatment.",
        "Unless your doctor says otherwise, drink enough water to pass about 2.5 litres "
        "of urine a day (pale-yellow urine is a good sign).",
        "Go to a hospital urgently for severe side/back pain, fever with pain, vomiting, "
        "or if you can't pass urine.",
    ]),
    "cyst": ("warning", [
        "Most kidney cysts are 'simple' cysts: harmless and usually need no treatment.",
        "A radiologist must check whether it is simple or complex (Bosniak class). "
        "Complex cysts may need follow-up scans or treatment.",
        "See a doctor if you have blood in the urine, back or side pain, or fever.",
    ]),
    "tumor": ("error", [
        "Please see a urologist soon. Only a doctor can confirm what this is, usually "
        "with a contrast CT or MRI.",
        "Many kidney masses found early are treatable, and this AI result can be wrong.",
        "Take this image and your full scan report to the appointment.",
    ]),
}


def show_list(items):
    st.markdown("\n".join(f"- {t}" for t in items))


ENTER_NAV_JS = """
<script>
(function () {
  if (window.__ckdEnterNav) return;
  window.__ckdEnterNav = true;
  document.addEventListener("keydown", function (e) {
    if (e.key !== "Enter" || e.isComposing) return;
    const t = e.target;
    if (!(t instanceof HTMLInputElement)) return;
    const form = t.closest('[data-testid="stForm"]');
    if (!form) return;
    if (t.getAttribute("role") === "combobox" && t.getAttribute("aria-expanded") === "true") return;
    e.preventDefault();
    e.stopPropagation();
    const fields = Array.from(form.querySelectorAll("input")).filter(
      (el) => !el.disabled && el.type !== "hidden" && el.offsetParent !== null);
    fields.sort((a, b) => {
      const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
      return Math.abs(ra.top - rb.top) > 10 ? ra.top - rb.top : ra.left - rb.left;
    });
    const i = fields.indexOf(t);
    t.blur();
    if (i >= 0 && i < fields.length - 1) {
      const next = fields[i + 1];
      next.focus();
      if (next.select && next.getAttribute("role") !== "combobox") next.select();
    } else {
      const btns = form.querySelectorAll("button");
      const btn = form.querySelector('[data-testid="stFormSubmitButton"] button, button[kind$="FormSubmit"]')
                  || btns[btns.length - 1];
      if (btn) setTimeout(() => btn.click(), 200);
    }
  }, true);
})();
</script>
"""


def enter_moves_to_next_field():
    """Enter = go to the next box; Enter in the last box = Check CKD risk."""
    try:
        st.html(ENTER_NAV_JS, unsafe_allow_javascript=True)
    except TypeError:
        pass


# ============================================================
# Page
# ============================================================
st.title("🩺 Kidney health checker")
st.caption("Research and education project. Not a medical diagnosis; always consult a doctor.")

tab1, tab2, tab3 = st.tabs(["Clinical data", "CT image", "About"])

# ---------------- Tab 1: clinical data ----------------
with tab1:
    bundle = load_tabular()
    if bundle is None:
        st.warning("Clinical model not found. Put best_ckd_xgb_pipeline.pkl next to app.py "
                   "(or in a `models` folder).")
    else:
        st.write("Enter the values you have. Leave a field empty if you don't know it.")
        values = {}
        feats = list(bundle["features"])
        bp_error = None
        with st.form("clinical_form", border=False, enter_to_submit=False):
            cols = st.columns(2)
            for i, f in enumerate(feats):
                label, unit, hint, kind = FEATURE_INFO.get(f, (f.replace("_", " ").capitalize(), "", "", "number"))
                full = f"{label} ({unit})" if unit else label
                with cols[i % 2]:
                    if f == "blood_pressure":
                        txt = st.text_input(full, placeholder="e.g. 120/80 · normal: below 130/85",
                                            key=f"in_{f}",
                                            help="Normal: below 130/85 mmHg. High-normal: 130–139 / "
                                                 "85–89. High: 140/90 or more (ISH 2020). Write it as "
                                                 "top/bottom, e.g. 120/80; the model uses the top number.")
                        values[f], values["_diastolic"], bp_error = parse_bp(txt)
                    elif isinstance(kind, dict):
                        choice = st.selectbox(full, list(kind.keys()), key=f"in_{f}", help=hint or None)
                        values[f] = kind[choice]
                    else:
                        v = st.number_input(full, value=None, min_value=0.0, step=0.1,
                                            placeholder="unknown", key=f"in_{f}", help=hint or None)
                        values[f] = v
            submitted = st.form_submit_button("Check CKD risk", type="primary")
        enter_moves_to_next_field()
        unit_notes = fix_units(values)
        given = sum(values.get(f) is not None for f in feats)
        if submitted:
            if bp_error:
                st.error(bp_error)
            elif given == 0:
                st.error("Enter at least one value first.")
            else:
                prob, reasons = tabular_predict(bundle, {k: (np.nan if values.get(k) is None
                                                             else values[k]) for k in feats})
                band = next(bd for bd in RISK_BANDS if prob < bd[0])
                _, level, colour, todo, rules = band
                m1, m2 = st.columns(2)
                for note in unit_notes:
                    st.info(note)
                m1.metric("Risk score", pct(prob))
                m2.markdown(f"**Risk level**  \n:{colour}-background[ {level} risk ]")
                st.progress(prob)
                st.caption("Low < 30% · Medium 30–70% · High ≥ 70%. This is a screening score from "
                           "the model, not the chance that you have CKD. Only blood and urine tests "
                           "(eGFR and urine albumin) can confirm CKD, so a high score means "
                           "'get tested', not 'you have CKD'.")
                if given < len(feats) / 2:
                    st.info(f"Only {given} of {len(feats)} values given, so this estimate is less reliable.")
                if reasons is not None:
                    reasons = reasons[reasons["feature"].map(lambda f: values.get(f) is not None)]
                if reasons is not None and len(reasons):
                    st.markdown("**What pushed the result** (red = towards CKD, green = away)")
                    for _, r in reasons.head(4).iterrows():
                        name = FEATURE_INFO.get(r["feature"], (r["feature"],))[0]
                        arrow = "🔴 towards CKD" if r["effect"] > 0 else "🟢 away from CKD"
                        st.write(f"- {name}: {arrow}")
                flags = value_flags(values)
                if flags:
                    st.markdown("**Your values**")
                    for kind, text in flags:
                        {"warn": st.warning, "ok": st.success}.get(kind, st.info)(text)
                st.markdown(f"**Next steps ({level.lower()} risk)**")
                show_list(todo)
                st.markdown(f"**Rules to follow every day ({level.lower()} risk)**")
                show_list(rules)
                with st.expander("Rules for the other risk levels"):
                    for _, lv, _, _, rl in RISK_BANDS:
                        if lv != level:
                            st.markdown(f"*{lv} risk*")
                            show_list(rl)
                st.caption("Based on the KDIGO 2024 CKD guideline. This is general information, "
                           "not a diagnosis or a treatment plan.")
        st.caption(f"Model: {bundle.get('model_name', 'XGBoost')} · trained on combined CKD datasets")

# ---------------- Tab 2: CT image ----------------
with tab2:
    ct = load_ct()
    if ct is None:
        st.warning("No CT model found. Put the .pt file from the EfficientNet (or ConvNeXt) "
                   "script in the `models` folder.")
    else:
        b = ct["bundle"]
        up = st.file_uploader("Upload one kidney CT slice", type=["jpg", "jpeg", "png", "bmp"],
                              key="ct_upload")
        if up is not None:
            try:
                img = Image.open(up)
                img.load()
            except Exception:
                st.error("That file couldn't be read as an image. Try a .jpg or .png.")
                img = None
            if img is not None:
                with st.spinner("Analysing ..."):
                    probs, cls, shown, cam = predict_with_gradcam(ct, img)
                c1, c2 = st.columns(2)
                c1.image(shown, caption="Your image (as the model sees it)", clamp=True,
                         width="stretch")
                c2.image(overlay(shown, cam), caption="Where the model looked (red = most)",
                         clamp=True, width="stretch")
                top = b["classes"][cls]
                msg = f"**{top}** · {pct(probs[cls])} confidence"
                (st.success if top.lower() == "normal" else st.warning)(msg)
                order = np.argsort(-probs)
                for i in order:
                    st.write(f"{b['classes'][i]}")
                    st.progress(float(probs[i]), text=f"{probs[i]:.1%}")
                if probs[cls] < 0.6:
                    st.info("The model is unsure about this image. A radiologist should review it.")
                kind, advice = CT_GUIDANCE.get(top.lower(), ("info", []))
                if advice:
                    st.markdown(f"**What to do ({top.lower()})**")
                    show_list(advice)
                tr = CT_RESULTS.get(b["model_name"], {}).get("tumor_recall")
                if tr is not None and top.lower() in ("normal", "cyst", "stone"):
                    st.caption(f"Note: in testing on new patients this model found only about "
                               f"{tr:.0%} of tumors, so this result does not rule out a tumor.")
                st.caption("A single CT slice is not a diagnosis. A radiologist must read the full scan.")
        f1 = b.get("test_macro_f1")
        st.caption(f"Model: {b['model_name']} · file: {os.path.basename(CT_MODEL)} · "
                   f"classes: {', '.join(b['classes'])}"
                   + (f" · test macro-F1 {f1:.3f}" if f1 is not None else ""))


# ---------------- Tab 3: about ----------------
with tab3:
    st.subheader("About this app")
    st.write(
        "This app was built as a machine-learning project on chronic kidney disease (CKD). "
        "It has two parts: a risk estimate from routine clinical values, and a check of a "
        "kidney CT image for a stone, cyst or tumour."
    )

    st.markdown("**How to use it**")
    show_list([
        "Clinical data: type the values from your lab report (leave unknown ones empty) "
        "and press Check CKD risk. You get a risk percentage, a risk level, and the rules "
        "to follow for that level.",
        "CT image: upload one kidney CT slice. You get the most likely finding, how sure the "
        "model is, and a heatmap of where it looked.",
    ])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Clinical model**")
        st.write(f"{TAB_RESULTS['model']}, compared against Logistic Regression, "
                 "Decision Tree, Random Forest and SVM.")
        m1, m2 = st.columns(2)
        m1.metric("Accuracy", f"{TAB_RESULTS['accuracy']:.1%}")
        m2.metric("ROC-AUC", f"{TAB_RESULTS['roc_auc']:.3f}")
        st.caption(f"F1 {TAB_RESULTS['f1']:.3f} on about {TAB_RESULTS['test_rows']:,} held-out "
                   "patients. Data: UCI CKD dataset and public Kaggle CKD datasets, merged on "
                   "common features (creatinine, blood pressure, blood sugar, haemoglobin, "
                   "blood urea and lifestyle factors).")
    with c2:
        st.markdown("**CT image model**")
        ct_loaded = load_ct()
        if ct_loaded is None:
            st.write("No CT model loaded.")
        else:
            name = ct_loaded["bundle"]["model_name"]
            st.write(f"{name} (transfer learning from ImageNet), compared against "
                     "the other CNNs in the project.")
            r = CT_RESULTS.get(name)
            if r:
                m1, m2 = st.columns(2)
                m1.metric("Accuracy", f"{r['accuracy']:.2%}")
                m2.metric("Macro-F1", f"{r['macro_f1']:.3f}")
                st.caption(f"On {r['test_images']:,} held-out CT images from patients the model "
                           "never saw (near-identical slices of the same patient are kept together). "
                           "A label-shuffle test confirmed there was no data leakage. With a random "
                           "split the score was above 99%, but that came from near-copies of the "
                           "same patient in train and test.")
            st.caption("Data: CT KIDNEY DATASET (Normal, Cyst, Tumor, Stone), "
                       "collected from hospitals in Dhaka, Bangladesh.")

    st.markdown("**Limitations**")
    show_list([
        "The models learned from public datasets; results on patients from other "
        "hospitals, scanners or countries may be lower.",
        "The clinical model gives a risk estimate, not a diagnosis. CKD is diagnosed by "
        "eGFR and urine albumin tests repeated over 3 months.",
        "The score is not a calibrated probability: it was learned from datasets with many "
        "CKD patients (in one of them about 9 in 10), so it can come out very high even "
        "when most values are normal.",
        "The CT model looks at one slice at a time; a radiologist reads the whole scan.",
        "The CT model finds Cyst, Normal and Stone well but misses most tumors on new "
        "patients: the dataset has only about 260 distinct patient groups.",
        "The advice shown is general (based on the KDIGO 2024 CKD guideline) and does not "
        "replace a doctor.",
    ])

    st.markdown("**Privacy**")
    st.write("Nothing you type or upload is saved. Values and images are used only to show "
             "the result on your screen and are gone when you close the page.")

    who = [(k, v) for k, v in [("Made by", PROJECT_INFO["made_by"]),
                               ("Supervisor", PROJECT_INFO["supervisor"]),
                               ("Institution", PROJECT_INFO["institution"])] if v]
    if who:
        st.markdown("**Project team**")
        for k, v in who:
            st.write(f"{k}: {v}")
    st.caption(f"Kidney health checker · {PROJECT_INFO['year']} · for research and education only")# ============================================================
# Kidney health checker - Streamlit app (step 1: runs locally / in Colab)
#   Tab 1: clinical values  -> XGBoost      (models/best_ckd_xgb_pipeline.pkl)
#   Tab 2: kidney CT image  -> EfficientNet (models/kidney_ct_efficientnet_b0.pt)
# Run:  streamlit run app.py
# ============================================================
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------
# ABOUT page settings: fill these in (empty = line is hidden)
# ------------------------------------------------------------
PROJECT_INFO = {
    "made_by": "",        # e.g. "Your name (ID 1234)"
    "supervisor": "",     # e.g. "Dr. ..."
    "institution": "",    # e.g. "Department of CSE, ... University"
    "year": "2026",
}
# Test-set results from YOUR training runs (update if you retrain)
TAB_RESULTS = {"model": "XGBoost", "accuracy": 0.854, "f1": 0.882, "roc_auc": 0.929,
               "test_rows": 2060}
CT_RESULTS = {  # by model name stored in the .pt file
    "efficientnet_b0": {"accuracy": 0.9973, "macro_f1": 0.9964, "test_images": 1830},
    "convnext_tiny": {"accuracy": 0.9989, "macro_f1": 0.9984, "test_images": 1830},
}
MODEL_DIRS = [os.path.join(HERE, "models"), HERE]   # models/ folder, or next to app.py


def find_file(names, ext):
    """First of `names` found in models/ or next to app.py; else any file with `ext`."""
    for d in MODEL_DIRS:
        for n in names:
            if os.path.exists(os.path.join(d, n)):
                return os.path.join(d, n)
    for d in MODEL_DIRS:
        others = sorted(f for f in os.listdir(d) if f.endswith(ext)) if os.path.isdir(d) else []
        if others:
            return os.path.join(d, others[0])
    return None


TAB_MODEL = find_file(["best_ckd_xgb_pipeline.pkl"], ".pkl")
# CT model: the first of these that exists (any .pt from the training scripts works,
# the file itself says which network it is)
CT_CANDIDATES = ["kidney_ct_efficientnet_b0.pt", "kidney_ct_convnext_tiny.pt",
                 "best_kidney_ct_cnn.pt"]


CT_MODEL = find_file(CT_CANDIDATES, ".pt")

st.set_page_config(page_title="Kidney health checker", page_icon="🩺", layout="wide")

# ------------------------------------------------------------
# Clinical features: labels, units, help (names = training names)
# ------------------------------------------------------------
FEATURE_INFO = {
    "serum_creatinine": ("Serum creatinine", "mg/dL", "Normal ≈ 0.6–1.2 mg/dL. A value in µmol/L "
                         "(e.g. 88) is converted automatically.", "number"),
    "blood_pressure": ("Blood pressure", "mmHg", "As recorded in the report", "number"),
    "albumin": ("Albumin", "", "", "number"),
    "blood_sugar": ("Blood sugar (glucose)", "mmol/L", "Fasting normal ≈ 3.9–5.6 mmol/L. "
                    "A value in mg/dL (e.g. 97) is also accepted.", "number"),
    "hemoglobin": ("Hemoglobin", "g/dL", "Normal ≈ 12–17 g/dL. A value in g/L (e.g. 135) "
                   "is converted automatically.", "number"),
    "blood_urea": ("Blood urea / BUN", "mg/dL", "Normal BUN ≈ 7–20", "number"),
    "smoking": ("Smoking", "", "", {"Unknown": None, "No": 0, "Yes (current or former)": 1}),
    "alcohol_consumption": ("Alcohol consumption", "", "0 = none, higher = more", "number"),
    "diet_salt_intake": ("Salt in diet", "", "", {"Unknown": None, "Low": 1, "Medium": 2, "High": 3}),
    "daily_hydration_l": ("Water per day", "litres", "", "number"),
}


# ------------------------------------------------------------
# Model loading (cached: loaded once per server)
# ------------------------------------------------------------
@st.cache_resource
def load_tabular():
    if TAB_MODEL is None:
        return None
    # Models saved with scikit-learn 1.5/1.6 reference a helper class that newer
    # versions removed; give pickle a stand-in so the file still opens.
    import sklearn.compose._column_transformer as _ct
    if not hasattr(_ct, "_RemainderColsList"):
        from collections import UserList

        class _RemainderColsList(UserList):
            pass

        _ct._RemainderColsList = _RemainderColsList
    return joblib.load(TAB_MODEL)


def build_cnn(name, n_classes):
    """Same architecture code as the training scripts."""
    if name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
        return m, m.features[-1]
    if name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_classes)
        return m, m.features[-1]
    if name == "resnet50":
        m = tvm.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m, m.layer4
    raise ValueError(f"unknown model {name}")


@st.cache_resource
def load_ct():
    if CT_MODEL is None:
        return None
    b = torch.load(CT_MODEL, map_location="cpu", weights_only=False)
    model, cam_layer = build_cnn(b["model_name"], len(b["classes"]))
    model.load_state_dict(b["state_dict"])
    model.eval()
    return {"bundle": b, "model": model, "cam_layer": cam_layer}


# ------------------------------------------------------------
# CT preprocessing: IDENTICAL to training (load_gray -> to_tensor3 -> normalize)
# ------------------------------------------------------------
def ct_preprocess(img, b):
    size = b["img_size"]
    g = img.convert("L")
    if b.get("robust", False):
        w, h = g.size
        crop = b.get("border_crop", 0.0)
        dx, dy = int(w * crop), int(h * crop)
        g = ImageOps.equalize(g.crop((dx, dy, w - dx, h - dy)))
    arr = np.asarray(g.resize((size, size), Image.BILINEAR), dtype=np.uint8)
    x = torch.from_numpy(arr.copy()).float().div(255).unsqueeze(0).expand(3, -1, -1)
    mean = torch.tensor(b["mean"]).view(3, 1, 1)
    std = torch.tensor(b["std"]).view(3, 1, 1)
    return (x - mean) / std, arr


def predict_with_gradcam(ct, img):
    b, model, layer = ct["bundle"], ct["model"], ct["cam_layer"]
    x, shown = ct_preprocess(img, b)
    store = {}

    def hook(_m, _i, out):
        store["acts"] = out
        out.register_hook(lambda g: store.__setitem__("grads", g))

    h = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            xb = x.unsqueeze(0).requires_grad_(True)
            out = model(xb)
            probs = F.softmax(out, 1)[0].detach().numpy()
            cls = int(out.argmax(1))
            model.zero_grad()
            out[0, cls].backward()
        w = store["grads"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * store["acts"]).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=shown.shape, mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        h.remove()
    return probs, cls, shown, cam


def overlay(gray, cam):
    """Red-yellow heatmap over the grayscale image (no matplotlib needed)."""
    base = np.stack([gray] * 3, -1).astype(np.float32) / 255
    heat = np.stack([np.clip(cam * 2, 0, 1), np.clip(cam * 2 - 1, 0, 1), np.zeros_like(cam)], -1)
    a = (0.55 * cam)[..., None]
    return ((1 - a) * base + a * heat).clip(0, 1)


# ------------------------------------------------------------
# Tabular helpers
# ------------------------------------------------------------
def pct(p):
    """Never claim 0% or 100%: no model is that certain."""
    return ">99%" if p >= 0.995 else "<1%" if p <= 0.005 else f"{p:.0%}"


def passthrough_matrix(pipe, X):
    """Do the 'prep' step by hand when it only passes numeric columns through.
    Avoids scikit-learn version differences: only XGBoost itself is used."""
    prep = pipe.named_steps["prep"]
    cols = []
    for name, trans, c in prep.transformers_:
        if name == "remainder" or (isinstance(trans, str) and trans == "drop"):
            continue
        if not (isinstance(trans, str) and trans == "passthrough"):
            raise ValueError("prep step is not a plain passthrough")
        cols += list(c)
    return X[cols].to_numpy(dtype=float), cols


def tabular_predict(bundle, values):
    X = pd.DataFrame([values]).reindex(columns=bundle["features"]).astype(float)
    pipe = bundle["pipeline"]
    clf = pipe.named_steps["clf"]
    try:
        prob = float(pipe.predict_proba(X)[0, 1])
    except Exception:            # scikit-learn version mismatch -> XGBoost directly
        Xt, _ = passthrough_matrix(pipe, X)
        prob = float(clf.predict_proba(Xt)[0, 1])
    reasons = None
    try:  # per-patient contributions from XGBoost (SHAP values)
        import xgboost as xgb
        try:
            Xt, names = passthrough_matrix(pipe, X)
        except Exception:
            Xt = pipe.named_steps["prep"].transform(X)
            names = [n.split("__", 1)[-1] for n in pipe.named_steps["prep"].get_feature_names_out()]
        contrib = clf.get_booster().predict(xgb.DMatrix(np.asarray(Xt, dtype=float),
                                                        feature_names=None), pred_contribs=True)[0][:-1]
        reasons = (pd.DataFrame({"feature": names, "effect": contrib})
                   .query("effect != 0").sort_values("effect", key=abs, ascending=False))
    except Exception:
        pass
    return prob, reasons


# ============================================================
# Guidance shown with the results (general education, not a prescription)
# Sources: KDIGO 2024 CKD guideline; AUA kidney-stone guideline; Bosniak
# classification of kidney cysts. Typical adult ranges are approximate.
# ============================================================
RISK_BANDS = [  # (upper limit, name, colour, next steps, daily rules)
    (0.30, "Low", "green",
     [
         "No urgent action needed.",
         "If you have diabetes, high blood pressure, or kidney disease in the family, "
         "get a kidney check once a year (blood creatinine/eGFR and urine albumin test).",
     ],
     [
         "Salt: under 5 g a day (about 1 teaspoon in total).",
         "Exercise: at least 150 minutes a week of moderate activity, like brisk walking.",
         "Don't smoke; keep a healthy weight.",
         "Eat plenty of vegetables, fruit, whole grains and nuts; limit processed and fast food.",
         "Drink water normally through the day.",
         "Avoid taking painkillers like ibuprofen or diclofenac often without a doctor.",
         "Check blood pressure and blood sugar at least once a year.",
     ]),
    (0.70, "Medium", "orange",
     [
         "See a doctor within the next few weeks.",
         "Get an eGFR blood test and a urine albumin-to-creatinine ratio (ACR) test; "
         "repeat them when your doctor says (CKD is confirmed only if changes last 3 months or more).",
     ],
     [
         "Salt: strictly under 5 g a day; avoid pickles, chips, instant noodles, fast food and "
         "extra salt at the table.",
         "Exercise: 150 minutes a week of moderate activity, if your doctor agrees.",
         "No smoking; limit alcohol.",
         "Check blood pressure at home every week and write it down.",
         "If you have diabetes, keep blood sugar in the range your doctor sets.",
         "Don't take ibuprofen, diclofenac, herbal medicines or supplements without asking a doctor.",
         "Don't use high-protein powders or very high-meat diets.",
         "Keep a healthy weight; eat more plant foods.",
     ]),
    (1.01, "High", "red",
     [
         "See a doctor soon, ideally a kidney specialist (nephrologist).",
         "Get an eGFR blood test and a urine ACR test to confirm and stage the disease.",
         "Take this result and all your reports to the appointment.",
     ],
     [
         "Follow your doctor's treatment plan; don't start or stop any medicine on your own.",
         "Salt: strictly under 5 g a day.",
         "Protein, potassium, phosphorus and water: eat and drink only the amounts your doctor "
         "or a kidney dietitian gives you. Don't cut or increase them on your own.",
         "No ibuprofen, diclofenac or other painkillers, herbal medicines or supplements "
         "without your kidney doctor's OK.",
         "Tell every doctor and pharmacist that you may have kidney disease (many medicine "
         "doses depend on it).",
         "Check blood pressure regularly at home; keep blood sugar controlled if diabetic.",
         "No smoking and no alcohol.",
         "Go to a hospital urgently if you have swelling of the legs or face, very little urine, "
         "shortness of breath, confusion or severe tiredness.",
     ]),
]


def parse_bp(text):
    """'130/80' -> (130, 80); '130' -> (130, None); '' -> (None, None); bad -> error."""
    import re
    t = (text or "").strip()
    if not t:
        return None, None, None
    m = re.fullmatch(r"(\d{2,3}(?:\.\d+)?)\s*(?:/\s*(\d{2,3}(?:\.\d+)?))?", t)
    if not m:
        return None, None, "Write blood pressure like 130/80, or just 130."
    sys_, dia = float(m.group(1)), (float(m.group(2)) if m.group(2) else None)
    if not 60 <= sys_ <= 260 or (dia is not None and not 30 <= dia <= 160):
        return None, None, "That blood pressure looks out of range. Check the numbers."
    if dia is not None and dia >= sys_:
        return None, None, "The first number (systolic) should be bigger than the second."
    return sys_, dia, None


UNIT_FIXES = [  # (feature, looks-like test, convert, message)
    ("serum_creatinine", lambda x: x > 20, lambda x: x / 88.4,
     "Serum creatinine {old:g} looks like µmol/L, so it was read as {new:.2f} mg/dL."),
    ("hemoglobin", lambda x: x > 25, lambda x: x / 10.0,
     "Hemoglobin {old:g} looks like g/L, so it was read as {new:.1f} g/dL."),
]


def fix_units(values):
    """Convert values that were clearly typed in another common unit. Returns messages."""
    notes = []
    # Blood sugar is typed in mmol/L (as on Bangladeshi reports) but the model
    # learned mg/dL: convert x18. A number of 35 or more is already mg/dL.
    bs = values.get("blood_sugar")
    if bs is not None:
        if bs < 35:
            values["blood_sugar"] = bs * 18.0
        else:
            notes.append(f"Blood sugar {bs:g} looks like mg/dL "
                         f"(= {bs / 18:.1f} mmol/L), so it was used as mg/dL.")
    for f, looks, conv, msg in UNIT_FIXES:
        v = values.get(f)
        if v is not None and looks(v):
            values[f] = conv(v)
            notes.append(msg.format(old=v, new=values[f]))
    return notes


def value_flags(v):
    """Plain-language notes for values outside typical adult ranges (only values entered)."""
    out = []
    sc, bp, bs = v.get("serum_creatinine"), v.get("blood_pressure"), v.get("blood_sugar")
    hb, bu = v.get("hemoglobin"), v.get("blood_urea")
    if sc is not None and sc > 1.3:
        out.append(("warn", f"Serum creatinine {sc:g} mg/dL is above the usual range "
                            "(about 0.6–1.3). Ask your doctor for an eGFR test."))
    if hb is not None and hb < 12:
        out.append(("warn", f"Hemoglobin {hb:g} g/dL is low (anaemia). Anaemia is common in "
                            "CKD; get it checked."))
    dia = v.get("_diastolic")
    bp_txt = f"{bp:g}/{dia:g}" if (bp is not None and dia is not None) else (f"{bp:g}" if bp else "")
    # Categories from the ISH 2020 hypertension guideline:
    # normal < 130/85, high-normal 130-139/85-89, hypertension >= 140/90.
    if bp is not None and (bp >= 140 or (dia is not None and dia >= 90)):
        out.append(("warn", f"Blood pressure {bp_txt} mmHg is high (hypertension). Get it checked "
                            "and treated; your doctor will set your target."))
    elif bp is not None and (bp >= 130 or (dia is not None and dia >= 85)):
        out.append(("info", f"Blood pressure {bp_txt} mmHg is high-normal. Less salt and more "
                            "exercise help; recheck it."))
    elif bp is not None:
        out.append(("ok", f"Blood pressure {bp_txt} mmHg is in the normal range."))
    # bs is in mg/dL here; show it in mmol/L (fasting: >= 7.0 diabetes, 5.6-6.9 pre-diabetes)
    if bs is not None and bs >= 126:
        out.append(("warn", f"Blood sugar {bs / 18:.1f} mmol/L is in the diabetes range if this "
                            "was a fasting test. Diabetes is a leading cause of CKD; see a doctor."))
    elif bs is not None and bs >= 100:
        out.append(("info", f"Blood sugar {bs / 18:.1f} mmol/L is in the pre-diabetes range if fasting."))
    if bu is not None and bu > 20:
        out.append(("info", f"Blood urea/BUN {bu:g} mg/dL is above the usual BUN range (about "
                            "7–20). It can rise with kidney problems or dehydration."))
    if v.get("smoking") == 1:
        out.append(("warn", "Smoking damages the kidneys and blood vessels. Quitting helps."))
    if v.get("diet_salt_intake") == 3:
        out.append(("warn", "High salt in your diet. Aim for under 5 g a day."))
    return out


CT_GUIDANCE = {
    "normal": ("success", [
        "The model did not find a stone, cyst or tumour in this slice.",
        "One slice can't show the whole kidney; a doctor reads the full scan.",
    ]),
    "stone": ("warning", [
        "See a urologist to confirm the stone and decide treatment.",
        "Unless your doctor says otherwise, drink enough water to pass about 2.5 litres "
        "of urine a day (pale-yellow urine is a good sign).",
        "Go to a hospital urgently for severe side/back pain, fever with pain, vomiting, "
        "or if you can't pass urine.",
    ]),
    "cyst": ("warning", [
        "Most kidney cysts are 'simple' cysts: harmless and usually need no treatment.",
        "A radiologist must check whether it is simple or complex (Bosniak class). "
        "Complex cysts may need follow-up scans or treatment.",
        "See a doctor if you have blood in the urine, back or side pain, or fever.",
    ]),
    "tumor": ("error", [
        "Please see a urologist soon. Only a doctor can confirm what this is, usually "
        "with a contrast CT or MRI.",
        "Many kidney masses found early are treatable, and this AI result can be wrong.",
        "Take this image and your full scan report to the appointment.",
    ]),
}


def show_list(items):
    st.markdown("\n".join(f"- {t}" for t in items))


ENTER_NAV_JS = """
<script>
(function () {
  if (window.__ckdEnterNav) return;          // add the listener only once
  window.__ckdEnterNav = true;
  document.addEventListener("keydown", function (e) {
    if (e.key !== "Enter" || e.isComposing) return;
    const t = e.target;
    if (!(t instanceof HTMLInputElement)) return;
    const form = t.closest('[data-testid="stForm"]');
    if (!form) return;
    // an open dropdown: let Enter pick the option first
    if (t.getAttribute("role") === "combobox" && t.getAttribute("aria-expanded") === "true") return;
    e.preventDefault();
    e.stopPropagation();
    const fields = Array.from(form.querySelectorAll("input")).filter(
      (el) => !el.disabled && el.type !== "hidden" && el.offsetParent !== null);
    // order as seen on screen: row by row, left to right
    fields.sort((a, b) => {
      const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
      return Math.abs(ra.top - rb.top) > 10 ? ra.top - rb.top : ra.left - rb.left;
    });
    const i = fields.indexOf(t);
    t.blur();                                 // saves the value just typed
    if (i >= 0 && i < fields.length - 1) {
      const next = fields[i + 1];
      next.focus();
      if (next.select && next.getAttribute("role") !== "combobox") next.select();
    } else {                                  // last field: press the button
      const btns = form.querySelectorAll("button");
      const btn = form.querySelector('[data-testid="stFormSubmitButton"] button, button[kind$="FormSubmit"]')
                  || btns[btns.length - 1];
      if (btn) setTimeout(() => btn.click(), 200);
    }
  }, true);
})();
</script>
"""


def enter_moves_to_next_field():
    """Enter = go to the next box; Enter in the last box = Check CKD risk."""
    try:
        st.html(ENTER_NAV_JS, unsafe_allow_javascript=True)
    except TypeError:            # older Streamlit without this option: skip quietly
        pass


# ============================================================
# Page
# ============================================================
st.title("🩺 Kidney health checker")
st.caption("Research and education project. Not a medical diagnosis; always consult a doctor.")

tab1, tab2, tab3 = st.tabs(["Clinical data", "CT image", "About"])

# ---------------- Tab 1: clinical data ----------------
with tab1:
    bundle = load_tabular()
    if bundle is None:
        st.warning("Clinical model not found. Put best_ckd_xgb_pipeline.pkl next to app.py "
                   "(or in a `models` folder).")
    else:
        st.write("Enter the values you have. Leave a field empty if you don't know it.")
        values = {}
        feats = list(bundle["features"])
        bp_error = None
        with st.form("clinical_form", border=False, enter_to_submit=False):
            cols = st.columns(2)
            for i, f in enumerate(feats):
                label, unit, hint, kind = FEATURE_INFO.get(f, (f.replace("_", " ").capitalize(), "", "", "number"))
                full = f"{label} ({unit})" if unit else label
                with cols[i % 2]:
                    if f == "blood_pressure":
                        txt = st.text_input(full, placeholder="e.g. 120/80 · normal: below 130/85",
                                            key=f"in_{f}",
                                            help="Normal: below 130/85 mmHg. High-normal: 130–139 / "
                                                 "85–89. High: 140/90 or more (ISH 2020). Write it as "
                                                 "top/bottom, e.g. 120/80; the model uses the top number.")
                        values[f], values["_diastolic"], bp_error = parse_bp(txt)
                    elif isinstance(kind, dict):
                        choice = st.selectbox(full, list(kind.keys()), key=f"in_{f}", help=hint or None)
                        values[f] = kind[choice]
                    else:
                        v = st.number_input(full, value=None, min_value=0.0, step=0.1,
                                            placeholder="unknown", key=f"in_{f}", help=hint or None)
                        values[f] = v
            submitted = st.form_submit_button("Check CKD risk", type="primary")
        enter_moves_to_next_field()
        unit_notes = fix_units(values)
        given = sum(values.get(f) is not None for f in feats)
        if submitted:
            if bp_error:
                st.error(bp_error)
            elif given == 0:
                st.error("Enter at least one value first.")
            else:
                prob, reasons = tabular_predict(bundle, {k: (np.nan if values.get(k) is None
                                                             else values[k]) for k in feats})
                band = next(bd for bd in RISK_BANDS if prob < bd[0])
                _, level, colour, todo, rules = band
                m1, m2 = st.columns(2)
                for note in unit_notes:
                    st.info(note)
                m1.metric("Risk score", pct(prob))
                m2.markdown(f"**Risk level**  \n:{colour}-background[ {level} risk ]")
                st.progress(prob)
                st.caption("Low < 30% · Medium 30–70% · High ≥ 70%. This is a screening score from "
                           "the model, not the chance that you have CKD. Only blood and urine tests "
                           "(eGFR and urine albumin) can confirm CKD, so a high score means "
                           "'get tested', not 'you have CKD'.")
                if given < len(feats) / 2:
                    st.info(f"Only {given} of {len(feats)} values given, so this estimate is less reliable.")
                if reasons is not None:
                    reasons = reasons[reasons["feature"].map(lambda f: values.get(f) is not None)]
                if reasons is not None and len(reasons):
                    st.markdown("**What pushed the result** (red = towards CKD, green = away)")
                    for _, r in reasons.head(4).iterrows():
                        name = FEATURE_INFO.get(r["feature"], (r["feature"],))[0]
                        arrow = "🔴 towards CKD" if r["effect"] > 0 else "🟢 away from CKD"
                        st.write(f"- {name}: {arrow}")
                flags = value_flags(values)
                if flags:
                    st.markdown("**Your values**")
                    for kind, text in flags:
                        {"warn": st.warning, "ok": st.success}.get(kind, st.info)(text)
                st.markdown(f"**Next steps ({level.lower()} risk)**")
                show_list(todo)
                st.markdown(f"**Rules to follow every day ({level.lower()} risk)**")
                show_list(rules)
                with st.expander("Rules for the other risk levels"):
                    for _, lv, _, _, rl in RISK_BANDS:
                        if lv != level:
                            st.markdown(f"*{lv} risk*")
                            show_list(rl)
                st.caption("Based on the KDIGO 2024 CKD guideline. This is general information, "
                           "not a diagnosis or a treatment plan.")
        st.caption(f"Model: {bundle.get('model_name', 'XGBoost')} · trained on combined CKD datasets")

# ---------------- Tab 2: CT image ----------------
with tab2:
    ct = load_ct()
    if ct is None:
        st.warning("No CT model found. Put the .pt file from the EfficientNet (or ConvNeXt) "
                   "script in the `models` folder.")
    else:
        b = ct["bundle"]
        up = st.file_uploader("Upload one kidney CT slice", type=["jpg", "jpeg", "png", "bmp"],
                              key="ct_upload")
        if up is not None:
            try:
                img = Image.open(up)
                img.load()
            except Exception:
                st.error("That file couldn't be read as an image. Try a .jpg or .png.")
                img = None
            if img is not None:
                with st.spinner("Analysing ..."):
                    probs, cls, shown, cam = predict_with_gradcam(ct, img)
                c1, c2 = st.columns(2)
                c1.image(shown, caption="Your image (as the model sees it)", clamp=True,
                         width="stretch")
                c2.image(overlay(shown, cam), caption="Where the model looked (red = most)",
                         clamp=True, width="stretch")
                top = b["classes"][cls]
                msg = f"**{top}** · {pct(probs[cls])} confidence"
                (st.success if top.lower() == "normal" else st.warning)(msg)
                order = np.argsort(-probs)
                for i in order:
                    st.write(f"{b['classes'][i]}")
                    st.progress(float(probs[i]), text=f"{probs[i]:.1%}")
                if probs[cls] < 0.6:
                    st.info("The model is unsure about this image. A radiologist should review it.")
                kind, advice = CT_GUIDANCE.get(top.lower(), ("info", []))
                if advice:
                    st.markdown(f"**What to do ({top.lower()})**")
                    show_list(advice)
                st.caption("A single CT slice is not a diagnosis. A radiologist must read the full scan.")
        f1 = b.get("test_macro_f1")
        st.caption(f"Model: {b['model_name']} · file: {os.path.basename(CT_MODEL)} · "
                   f"classes: {', '.join(b['classes'])}"
                   + (f" · test macro-F1 {f1:.3f}" if f1 is not None else ""))


# ---------------- Tab 3: about ----------------
with tab3:
    st.subheader("About this app")
    st.write(
        "This app was built as a machine-learning project on chronic kidney disease (CKD). "
        "It has two parts: a risk estimate from routine clinical values, and a check of a "
        "kidney CT image for a stone, cyst or tumour."
    )

    st.markdown("**How to use it**")
    show_list([
        "Clinical data: type the values from your lab report (leave unknown ones empty) "
        "and press Check CKD risk. You get a risk percentage, a risk level, and the rules "
        "to follow for that level.",
        "CT image: upload one kidney CT slice. You get the most likely finding, how sure the "
        "model is, and a heatmap of where it looked.",
    ])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Clinical model**")
        st.write(f"{TAB_RESULTS['model']}, compared against Logistic Regression, "
                 "Decision Tree, Random Forest and SVM.")
        m1, m2 = st.columns(2)
        m1.metric("Accuracy", f"{TAB_RESULTS['accuracy']:.1%}")
        m2.metric("ROC-AUC", f"{TAB_RESULTS['roc_auc']:.3f}")
        st.caption(f"F1 {TAB_RESULTS['f1']:.3f} on about {TAB_RESULTS['test_rows']:,} held-out "
                   "patients. Data: UCI CKD dataset and public Kaggle CKD datasets, merged on "
                   "common features (creatinine, blood pressure, blood sugar, haemoglobin, "
                   "blood urea and lifestyle factors).")
    with c2:
        st.markdown("**CT image model**")
        ct_loaded = load_ct()
        if ct_loaded is None:
            st.write("No CT model loaded.")
        else:
            name = ct_loaded["bundle"]["model_name"]
            st.write(f"{name} (transfer learning from ImageNet), compared against "
                     "the other CNNs in the project.")
            r = CT_RESULTS.get(name)
            if r:
                m1, m2 = st.columns(2)
                m1.metric("Accuracy", f"{r['accuracy']:.2%}")
                m2.metric("Macro-F1", f"{r['macro_f1']:.3f}")
                st.caption(f"On {r['test_images']:,} held-out CT images, using a split that keeps "
                           "near-identical slices of the same patient out of the test set. "
                           "A label-shuffle test confirmed there was no data leakage.")
            st.caption("Data: CT KIDNEY DATASET (Normal, Cyst, Tumor, Stone), "
                       "collected from hospitals in Dhaka, Bangladesh.")

    st.markdown("**Limitations**")
    show_list([
        "The models learned from public datasets; results on patients from other "
        "hospitals, scanners or countries may be lower.",
        "The clinical model gives a risk estimate, not a diagnosis. CKD is diagnosed by "
        "eGFR and urine albumin tests repeated over 3 months.",
        "The score is not a calibrated probability: it was learned from datasets with many "
        "CKD patients (in one of them about 9 in 10), so it can come out very high even "
        "when most values are normal.",
        "The CT model looks at one slice at a time; a radiologist reads the whole scan.",
        "The advice shown is general (based on the KDIGO 2024 CKD guideline) and does not "
        "replace a doctor.",
    ])

    st.markdown("**Privacy**")
    st.write("Nothing you type or upload is saved. Values and images are used only to show "
             "the result on your screen and are gone when you close the page.")

    who = [(k, v) for k, v in [("Made by", PROJECT_INFO["made_by"]),
                               ("Supervisor", PROJECT_INFO["supervisor"]),
                               ("Institution", PROJECT_INFO["institution"])] if v]
    if who:
        st.markdown("**Project team**")
        for k, v in who:
            st.write(f"{k}: {v}")
    st.caption(f"Kidney health checker · {PROJECT_INFO['year']} · for research and education only")
