set -euo pipefail
host=$1
node=/home/pnord/phoebe-corpus-compute/v1.2.0-batch
b=/home/pnord/phoebe-native-corpus/v1.2.0-batch/expansion
py=/home/pnord/scratch/sz-her-native-pQYptUBk/.venv/bin/python
if [[ $host == somerville ]]; then py=/home/pnord/phoebe-corpus-compute/v1.1.0/runtime/.venv/bin/python; fi
mkdir -p "$b/parity/$host"
if [[ $host == cabbage ]]; then
 mkdir -p "$node/software" "$node/metadata" "$node/references"
 rsync -a --exclude=__pycache__ "$b/software/" "$node/software/"
 rsync -a "$b/metadata/templates.json" "$node/metadata/"
 rsync -a "$b/parity/references/" "$node/references/"
 nice -n 12 "$py" -B "$node/software/reference_suite.py"
 rsync -a "$node/parity-evidence/" "$b/parity/$host/"
else
 ssh -o BatchMode=yes "$host" "mkdir -p $node/software $node/metadata $node/references"
 rsync -a --exclude=__pycache__ "$b/software/" "$host:$node/software/"
 rsync -a "$b/metadata/templates.json" "$host:$node/metadata/"
 rsync -a "$b/parity/references/" "$host:$node/references/"
 ssh -o BatchMode=yes "$host" "nice -n 12 $py -B $node/software/reference_suite.py"
 rsync -a "$host:$node/parity-evidence/" "$b/parity/$host/"
fi
