# Récupération sur le PC des sorties copiées sur le Drive par les notebooks Colab
# (drive_data.sync_outputs, PeriodicSync) : résumés, journaux, tableaux, figures et sorties par
# tuile (sorties/*.npz, légères), sans poids. `make harvest-all` prend aussi les checkpoints
# (runs/checkpoints/ → checkpoints/) ; --update : un fichier local plus récent reste en place.
RUNS_REMOTE ?= gdrive:SatSegOnboard/runs/experiments
CKPT_REMOTE ?= gdrive:SatSegOnboard/runs/checkpoints

harvest:
	rclone copy $(RUNS_REMOTE) experiments --include '*.json' --include '*.csv' \
		--include '*.md' --include '*.png' --include '*.txt' --include '*.npz'

harvest-all:
	rclone copy $(RUNS_REMOTE) experiments --update --progress
	rclone copy $(CKPT_REMOTE) checkpoints --update --progress

.PHONY: harvest harvest-all
