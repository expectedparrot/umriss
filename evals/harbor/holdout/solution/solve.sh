#!/bin/bash
set -eu
cd /study/submission
python - <<'PY'
import csv, json
items = {"borrow": "Borrowed a book", "wifi": "Used Wi-Fi", "event": "Attended an event"}
metadata = dict(schema_version=1, wave="W1", battery="Library", topic="Library use", context="Library visitors",
                items={k: dict(question_stem="During your visit, did you do this?", item_text=v,
                               option_codes=["1","2"], option_labels=["Yes","No"], scale={"type":"nominal"})
                       for k,v in items.items()},
                truth={"borrow":[.65,.35], "wifi":[.4,.6], "event":[.58,.42]})
with open("metadata.json","w") as f:
    json.dump(metadata,f)
with open("branches.csv","w") as f:
    w=csv.writer(f)
    w.writerow(["support_id","job_id","item","option_index","option_code","option_label","probability"])
    for sid,branch,counts in [(1,"north",[80,30,40]),(2,"south",[20,70,80])]:
        for item,n in zip(items,counts):
            for i,p in enumerate([n/100,1-n/100]):
                w.writerow([sid,branch,item,i,i+1,["Yes","No"][i],p])
PY
umriss fit --support branches.csv --metadata metadata.json --exclude-item event --rho 0.001 --tag library --out . > fit.json
python - <<'PY'
import csv,json
with open("library_predictions.csv") as f:
    p=next(float(r["prediction"]) for r in csv.DictReader(f) if r["item"]=="event" and r["option_label"]=="Yes")
with open("summary.json","w") as f:
    json.dump(dict(forecast_yes=p, observed_yes=.58, absolute_error=abs(p-.58),
                   interpretation="Underprediction" if p<.58 else "Overprediction"),f)
PY
