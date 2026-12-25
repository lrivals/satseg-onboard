#!/usr/bin/env bash
# Jeux de données dans data/, archivés sur Google Drive (docs/data-drive.md).
#
#   tools/get_datasets.sh check                      état de chaque jeu (rien n'est téléchargé)
#   tools/get_datasets.sh ready <jeu>…               code de sortie 0 si tous sont prêts
#   tools/get_datasets.sh download <jeu>…            téléchargement direct (tools/telecharger.py)
#   tools/get_datasets.sh pack <jeu>…                data/<racine> → data_archives/<jeu>.tar
#   tools/get_datasets.sh unpack <dossier> <jeu>…    <dossier>/<jeu>.tar → data/ (Colab : Drive monté)
#   tools/get_datasets.sh push <jeu>…                pack, puis rclone vers $DRIVE_REMOTE
#   tools/get_datasets.sh pull <jeu>…                si absent : rclone depuis $DRIVE_REMOTE, unpack
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data}"                 # remplacé par les tests
ARCHIVE_DIR="${ARCHIVE_DIR:-$ROOT/data_archives}"
DRIVE_REMOTE="${DRIVE_REMOTE:-gdrive:SatSegOnboard/data}"  # remote rclone des archives
if [[ -z "${PYTHON:-}" ]]; then                    # interpréteur de tools/telecharger.py
  if [[ -x "$ROOT/.venv/bin/python" ]]; then PYTHON="$ROOT/.venv/bin/python"; else PYTHON=python3; fi
fi

# Un fichier marqueur par jeu, relatif à data/ : présent ⇔ jeu prêt (posé par tools/telecharger.py).
declare -A MARKER=(
  [sen1floods11]="raw/sen1floods11/.complet"
  [cloudsen12]="raw/cloudsen12/.complet"
)
# Dossier racine sous data/ quand il diffère du nom du jeu (défaut : le nom).
declare -A DIR=(
  [sen1floods11]="raw/sen1floods11"
  [cloudsen12]="raw/cloudsen12"
)
# Sous-dossiers de la racine laissés hors de l'archive (séparés par des espaces).
# cloudsen12 : seuls 509/ (patchs 509x509), les métadonnées et le marqueur vont sur le Drive ;
# 2000/ (patchs 2000x2000, si téléchargés) reste local, faute de quota ; cache_* (lecture rapide,
# satseg.data.jeux) se reconstruit à partir de 509/.
declare -A EXCLUDE=(
  [cloudsen12]="2000 cache_*"
)

known() {
  [[ -n "${MARKER[$1]:-}" ]] || { echo "jeu inconnu : $1 (connus : ${!MARKER[*]})" >&2; exit 1; }
}

check() {
  local ds=$1
  if [[ -e "$DATA_DIR/${MARKER[$ds]}" ]]; then
    echo "$ds: prêt (${MARKER[$ds]})"
  else
    echo "$ds: absent (${MARKER[$ds]})"
    return 1
  fi
}

# Téléchargement direct (idempotent : rien si le marqueur est là ; tools/telecharger.py reprend
# un téléchargement interrompu et pose le marqueur à la fin).
download() {
  local ds=$1 dir=${DIR[$1]:-$1}
  check "$ds" > /dev/null && { echo "$ds: déjà prêt"; return 0; }
  case "$ds" in
    sen1floods11 | cloudsen12)
      "$PYTHON" "$ROOT/tools/telecharger.py" "$ds" --dest "$DATA_DIR/$dir" || return 1
      ;;
    *) echo "$ds: pas de téléchargement direct, utiliser : $0 pull $ds" >&2; return 1 ;;
  esac
  check "$ds"
}

# Archive d'un jeu prêt : un tar non compressé (les GeoTIFF le sont déjà), liens suivis (-h),
# archives téléchargées, fichiers partiels et sous-dossiers de EXCLUDE laissés dehors.
# Écrit en .part puis renommé : un .tar est complet.
pack() {
  local ds=$1 dir=${DIR[$1]:-$1} sub
  local excl=(--exclude='*.zip' --exclude='*.part' --exclude='*.tar' --exclude=__MACOSX)
  local -a subs
  read -ra subs <<< "${EXCLUDE[$ds]:-}"   # découpage sans expansion des motifs (cache_* reste littéral)
  for sub in "${subs[@]}"; do excl+=(--exclude="$dir/$sub"); done
  check "$ds" > /dev/null || { echo "$ds: absent, rien à archiver" >&2; return 1; }
  mkdir -p "$ARCHIVE_DIR"
  echo "archivage de data/$dir → $ARCHIVE_DIR/$ds.tar${EXCLUDE[$ds]:+ (sans ${EXCLUDE[$ds]})}"
  tar -chf "$ARCHIVE_DIR/$ds.tar.part" -C "$DATA_DIR" "${excl[@]}" "$dir"
  mv "$ARCHIVE_DIR/$ds.tar.part" "$ARCHIVE_DIR/$ds.tar"
}

# Extraction depuis un dossier d'archives (Drive monté sur Colab) : une lecture séquentielle du
# tar, puis les fichiers sont lus sur le disque local, jamais à travers le montage.
unpack() {
  local src=$1 ds=$2
  if check "$ds" > /dev/null; then
    echo "$ds: déjà prêt"
    return 0
  fi
  [[ -f "$src/$ds.tar" ]] || { echo "$ds: pas d'archive $src/$ds.tar" >&2; return 1; }
  mkdir -p "$DATA_DIR"
  echo "extraction de $src/$ds.tar"
  tar -xf "$src/$ds.tar" -C "$DATA_DIR"
  check "$ds"
}

need_rclone() {
  local remote=${DRIVE_REMOTE%%:*}
  command -v rclone > /dev/null || {
    echo "rclone absent : sudo apt install rclone, puis rclone config create $remote drive scope=drive" >&2
    return 1
  }
  rclone listremotes | grep -qx "$remote:" || {
    echo "remote $remote absent : rclone config create $remote drive scope=drive" >&2
    return 1
  }
}

# Envoi d'un jeu prêt sur Google Drive (PC) ; l'archive reste dans data_archives/.
push() {
  local ds=$1
  need_rclone || return 1
  pack "$ds"
  echo "envoi de $ARCHIVE_DIR/$ds.tar → $DRIVE_REMOTE"
  rclone copy "$ARCHIVE_DIR/$ds.tar" "$DRIVE_REMOTE" --progress
}

# Jeu absent en local : son archive est récupérée sur Google Drive, puis extraite.
# Ne remplace jamais un jeu déjà présent.
pull() {
  local ds=$1
  if check "$ds" > /dev/null; then
    echo "$ds: déjà prêt"
    return 0
  fi
  need_rclone || return 1
  mkdir -p "$ARCHIVE_DIR"
  echo "récupération de $DRIVE_REMOTE/$ds.tar → $ARCHIVE_DIR"
  rclone copy "$DRIVE_REMOTE/$ds.tar" "$ARCHIVE_DIR" --progress || return 1
  unpack "$ARCHIVE_DIR" "$ds"
}

[[ $# -gt 0 ]] || { sed -n '2,10p' "$0"; exit 1; }
cmd=$1; shift
case "$cmd" in
check)
  for ds in "${!MARKER[@]}"; do check "$ds" || true; done
  ;;
ready)
  for ds in "$@"; do known "$ds"; check "$ds" || exit 1; done
  ;;
download | pack | push | pull)
  status=0
  for ds in "$@"; do known "$ds"; "$cmd" "$ds" || status=1; done
  exit $status
  ;;
unpack)
  [[ $# -ge 2 ]] || { echo "usage : $0 unpack <dossier> <jeu>…" >&2; exit 1; }
  src=$1; shift
  status=0
  for ds in "$@"; do known "$ds"; unpack "$src" "$ds" || status=1; done
  exit $status
  ;;
*)
  echo "commande inconnue : $cmd" >&2; sed -n '2,10p' "$0"; exit 1
  ;;
esac
