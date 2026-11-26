# =====================================================================
# LLM Claim Checker: comparing prompting strategies
# Model: openai/gpt-oss-20b via Groq (temperature 0)
# Run in Google Colab or locally. Each "# %%" block is one notebook cell.
# NEVER paste your API key into this file. Use an environment variable
# (GROQ_API_KEY) or enter it when asked.
# =====================================================================

# %% Cell 1: install (uncomment in Colab)
# !pip install -q requests pandas scikit-learn gradio matplotlib seaborn

# %% Cell 2: config and LLM call
import os, json, re, time, requests
from getpass import getpass

API_KEY = os.environ.get("GROQ_API_KEY") or getpass("Groq API key: ")
GROQ_MODEL = "openai/gpt-oss-20b"   # change if Groq retires this name
RUN_DEMO = False                    # set True to launch the Gradio demo

def call_llm(prompt, temperature=0.0):
    """Call Groq's chat API with retries on rate-limit / overload errors."""
    last = None
    for attempt in range(4):
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": "Bearer " + API_KEY},
            json={"model": GROQ_MODEL, "temperature": temperature,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=90)
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"]
        last = f"{r.status_code}: {r.text[:150]}"
        if r.status_code in (429, 500, 503):
            time.sleep(3 * (attempt + 1))
            continue
        break
    raise RuntimeError(("Groq error " + str(last)).replace(API_KEY, "KEY"))

# %% Cell 3: test set (25 claims)
TEST_SET = [
    # TRUE
    ("Water boils at 100 degrees Celsius at sea level.", "TRUE"),
    ("The Earth orbits the Sun.", "TRUE"),
    ("Bengaluru is the capital of Karnataka.", "TRUE"),
    ("India gained independence from British rule in 1947.", "TRUE"),
    ("Humans have 23 pairs of chromosomes.", "TRUE"),
    ("Mount Everest is the highest mountain above sea level.", "TRUE"),
    ("The Sahara is the largest hot desert in the world.", "TRUE"),
    ("Humans first landed on the Moon in 1969.", "TRUE"),
    # FALSE
    ("Vaccines cause autism.", "FALSE"),
    ("The Great Wall of China is visible to the naked eye from the Moon.", "FALSE"),
    ("Humans only use 10 percent of their brains.", "FALSE"),
    ("Drinking bleach cures COVID-19.", "FALSE"),
    ("5G towers spread COVID-19.", "FALSE"),
    ("Lightning never strikes the same place twice.", "FALSE"),
    ("Sugar makes children hyperactive.", "FALSE"),
    ("Goldfish have a memory of only three seconds.", "FALSE"),
    ("Cracking your knuckles causes arthritis.", "FALSE"),
    ("Antibiotics are effective against viral infections like the flu.", "FALSE"),
    ("Sharks are mammals.", "FALSE"),
    ("The Earth is flat.", "FALSE"),
    # UNVERIFIABLE
    ("It will rain in Bengaluru on 1 January 2031.", "UNVERIFIABLE"),
    ("A private company's CEO is secretly planning to resign next month.", "UNVERIFIABLE"),
    ("Next year's monsoon will be exactly 5 percent above average.", "UNVERIFIABLE"),
    ("My neighbour's cat can predict earthquakes.", "UNVERIFIABLE"),
    ("A new startup will be worth one billion dollars by 2030.", "UNVERIFIABLE"),
]
LABELS = ["TRUE", "FALSE", "UNVERIFIABLE"]

# %% Cell 4: three prompting strategies
JSON_SPEC = ('Respond ONLY with JSON: {"verdict": "TRUE|FALSE|UNVERIFIABLE", '
             '"confidence": 0-100, "explanation": "one or two sentences"}')

def prompt_zero_shot(claim):
    return (f'Is the following claim true, false, or unverifiable?\n'
            f'Claim: "{claim}"\n{JSON_SPEC}')

def prompt_structured(claim):
    return (f'You are a careful fact-checker. Think step by step:\n'
            f'1) What exactly is being claimed?\n'
            f'2) What well-established evidence supports or contradicts it?\n'
            f'3) Could this be checked at all with public evidence?\n'
            f'Then decide.\nClaim: "{claim}"\n{JSON_SPEC}')

FEW_SHOT = """Examples:
Claim: "Paris is the capital of France." -> {"verdict":"TRUE","confidence":99,"explanation":"Well-established fact."}
Claim: "Eating carrots gives you night vision." -> {"verdict":"FALSE","confidence":90,"explanation":"Carrots support eye health but do not give night vision; this was WWII propaganda."}
Claim: "My friend will win the lottery next year." -> {"verdict":"UNVERIFIABLE","confidence":95,"explanation":"A future event about a private individual cannot be verified."}
"""

def prompt_few_shot_abstain(claim):
    return (f'You are a cautious fact-checker. Use TRUE or FALSE only when '
            f'well-established evidence exists. Use UNVERIFIABLE for future '
            f'events, private information, or claims with no public evidence. '
            f'Do not guess.\n{FEW_SHOT}\nClaim: "{claim}"\n{JSON_SPEC}')

STRATEGIES = {
    "zero_shot": prompt_zero_shot,
    "structured_reasoning": prompt_structured,
    "few_shot_abstain": prompt_few_shot_abstain,
}

# %% Cell 5: parse the model's reply
def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0))
        v = str(d.get("verdict", "")).upper().strip()
        if v not in LABELS:
            v = "UNVERIFIABLE"
        return v, d.get("confidence"), d.get("explanation", "")
    except Exception:
        return "PARSE_ERROR", None, text[:200]

def check_claim(claim, strategy="few_shot_abstain"):
    return parse(call_llm(STRATEGIES[strategy](claim)))

# %% Cell 6: run the evaluation (25 claims x 3 strategies = 75 calls)
import pandas as pd

print("Testing the API connection...")
print(call_llm("Say hello"))

rows = []
for strat in STRATEGIES:
    for claim, gold in TEST_SET:
        try:
            pred, conf, expl = check_claim(claim, strat)
        except Exception as e:
            pred, conf, expl = "API_ERROR", None, str(e)[:150]
        rows.append(dict(strategy=strat, claim=claim, gold=gold,
                         pred=pred, confidence=conf, explanation=expl))
        time.sleep(2)   # stay under rate limits
    print(strat, "done")
df = pd.DataFrame(rows)
df.to_csv("results.csv", index=False)
print(df.pred.value_counts())

# %% Cell 7: metrics, confusion matrices, error analysis
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt, seaborn as sns

summary = []
for strat, g in df.groupby("strategy"):
    summary.append(dict(
        strategy=strat,
        accuracy=round(accuracy_score(g.gold, g.pred), 3),
        macro_f1=round(f1_score(g.gold, g.pred, labels=LABELS,
                                average="macro", zero_division=0), 3)))
print(pd.DataFrame(summary).sort_values("accuracy", ascending=False).to_string(index=False))

print("\nPer-class accuracy:")
print(df.assign(correct=df.gold == df.pred)
        .groupby(["strategy", "gold"]).correct.mean().unstack().round(2))

print("\nAverage confidence (False = wrong, True = right):")
print(df.assign(correct=df.gold == df.pred).dropna(subset=["confidence"])
        .groupby(["strategy", "correct"]).confidence.mean().unstack().round(1))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (strat, g) in zip(axes, df.groupby("strategy")):
    cm = confusion_matrix(g.gold, g.pred, labels=LABELS)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=LABELS, yticklabels=LABELS)
    ax.set_title(strat); ax.set_xlabel("Predicted"); ax.set_ylabel("Gold")
plt.tight_layout(); plt.savefig("confusion_matrices.png", dpi=150); plt.show()

errs = df[df.gold != df.pred][["strategy", "claim", "gold", "pred", "explanation"]]
print("\nNumber of errors:", len(errs))
pd.set_option("display.max_colwidth", 120)
print(errs.to_string(index=False))

# %% Cell 8: Gradio demo (optional)
if RUN_DEMO:
    import gradio as gr
    def demo(claim, strategy):
        return check_claim(claim, strategy)
    gr.Interface(
        fn=demo,
        inputs=[gr.Textbox(label="Enter a claim", lines=2),
                gr.Dropdown(list(STRATEGIES), value="few_shot_abstain",
                            label="Prompt strategy")],
        outputs=[gr.Textbox(label="Verdict"), gr.Number(label="Confidence (0-100)"),
                 gr.Textbox(label="Explanation")],
        title="LLM Claim Checker",
        description="Research prototype. Not a substitute for professional fact-checking."
    ).launch(share=True)
