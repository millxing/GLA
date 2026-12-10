#!/bin/bash
s=$1
S=/private/tmp/claude-501/-Users-robschoen-Dropbox-CC-GLA/0ed4a115-e329-4a5f-aa4b-0642ab3039b9/scratchpad
cd /Users/robschoen/Dropbox/CC/GLA
/opt/miniconda3/envs/gla_admin/bin/python backend/admin/cli.py --repo-dir /Users/robschoen/Data/NBA_Data build-xrapm-base --season $s --phase regular --stage all --output-root $S/xr --overwrite > $S/xr/build_$s.log 2>&1
echo done $s
