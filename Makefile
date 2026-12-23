# Récupération sur le PC des sorties copiées sur le Drive par les notebooks Colab
# (drive_data.sync_outputs, PeriodicSync) : résumés, journaux, tableaux et figures, sans
# poids ni checkpoints. `make harvest-all` prend aussi les checkpoints (docs/data-drive.md).
RUNS_REMOTE ?= gdrive:SatSegOnboard/runs/experiments

harvest:
	rclone copy $(RUNS_REMOTE) experiments --include '*.json' --include '*.csv' \
		--include '*.md' --include '*.png' --include '*.txt'

harvest-all:
	rclone copy $(RUNS_REMOTE) experiments --progress

.PHONY: harvest harvest-all
