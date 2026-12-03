#!/bin/bash
# ship_site.sh REL_DIR : gated; builds the static site (frontend + models ONLY) and force-pushes ONE commit to the public NikitHamal/asr repo.
set -e
export GIT_ASKPASS=/tmp/gitenv.sh GIT_TERMINAL_PROMPT=0
R=${1%/}; F=/work/Shrota/web_frontend_pro; W=/work/asr_site; OLD=/work/asr_old
if [ -z "$DRYRUN" ]; then python3 /work/Shrota/scripts/box/gate.py $R || { echo "gate: not shipping"; exit 0; }; fi
rm -rf $W $OLD; mkdir -p $W/model; git clone -q --depth 1 https://github.com/NikitHamal/asr.git $OLD
cp -r $F/index.html $F/css $F/js $W/; cp -r $OLD/vendor $W/vendor
# keep the Fast tier across re-ships (first ship: the repo's model/ IS the fast model)
if [ -d $OLD/model_fast ]; then cp -r $OLD/model_fast $W/model_fast; else cp -r $OLD/model $W/model_fast; fi
touch $W/.nojekyll
cp $R/tokenizer.json $R/fbank.json $R/lm.json.gz $R/bench.json $W/model/
cp -r $R/samples $W/samples; cp $R/samples.json $W/samples/samples.json
cd $W/model && split -b 90000000 -d -a 1 $R/model.int8.onnx model.int8.onnx.part
python3 - <<PY
import json, glob, os
m = json.load(open("$R/meta.json")); ev = json.load(open("$R/lm_eval.json"))
parts = sorted(os.path.basename(p) for p in glob.glob("$W/model/model.int8.onnx.part*"))
sz = round(os.path.getsize("$R/model.int8.onnx") / 1e6)
m.update(parts=parts, size_mb=sz, type="w2v-ctc", label="Shrota Pro",
         build="Pro · w2v-BERT-2.0 acoustic model (16 layers) · int8 · runs fully in your browser (nothing is uploaded)")
json.dump(m, open("$W/model/meta.json", "w"))
sets = list(ev["test"]); mean = sum(ev["test"][s]["beam_lm"]["wer"] for s in sets) / len(sets)
leg = [ev["test"][s]["beam_lm"]["wer"] for s in ("test_slr54", "test_fleurs", "test_cv17")]
pro, fast = sum(leg) / 3, (34.99 + 36.71 + 42.99) / 3
json.dump({"default": "model" if pro < fast else "model_fast", "pro_mean_wer": round(pro, 2), "fast_mean_wer": round(fast, 2),
           "pro_mean_wer_all": round(mean, 2)}, open("$W/tiers.json", "w"))
if not os.environ.get("DRYRUN"): json.dump({"candidate": "$R", "metric": mean}, open("/work/release/shipped.json", "w"))
print("default tier:", "pro" if pro < fast else "fast", round(pro, 2), "vs", round(fast, 2), "size", sz, "MB")
PY
cd $W; sed -i "s/≈220 MB download/≈$(python3 -c "import json;print(json.load(open('$W/model/meta.json'))['size_mb'])") MB download/" index.html
cat > README.md <<'MD'
# ASR demo
Static in-browser Nepali speech recognition demo (Devanagari + Romanized). Open the GitHub Pages site and record or upload audio; processing happens locally in your browser.
MD
du -sh .; git init -q -b main; git config user.name NikitHamal; git config user.email nikithamal@users.noreply.github.com
git add -A; git commit -q -m "ASR demo"
if [ -n "$DRYRUN" ]; then echo "DRYRUN: built $W, not pushing"; ls -la $W/model | head -20; exit 0; fi
git remote add origin https://github.com/NikitHamal/asr.git; git push -q --force origin main
echo "$(date -u +%H:%M:%S) SHIPPED $R" >> /work/logs/chain.out; git log --oneline
