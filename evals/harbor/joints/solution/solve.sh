#!/bin/bash
set -eu
cd /study/submission
python - <<'PY'
import json
items = {}
for k,q,labels in [
    ("mode","What is your main mode?",["Bus","Rail","Ferry"]),
    ("pass","Do you own a pass?",["Yes","No"]),
    ("frequency","How often do you ride?",["Rarely","Sometimes","Often","Daily"])]:
    scale = {"type":"ordinal","direction":"low_to_high"} if k=="frequency" else {"type":"nominal"}
    items[k] = dict(question_stem=q,item_text=k,option_labels=labels,scale=scale,
                    option_codes=[str(i+1) for i in range(len(labels))])
with open("metadata.json","w") as f:
    json.dump(dict(schema_version=1,wave="W1",battery="Transit",context="Weekday riders",topic="Transit",items=items),f)
PY
umriss prior build-joints --metadata metadata.json --pair mode:pass --pair mode:frequency --population 'Weekday riders' --tag transit --out .
echo '3 by 2 and 3 by 4. All cells of each table sum to one.' > README.md
