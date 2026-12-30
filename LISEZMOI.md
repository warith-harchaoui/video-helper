# Video Helper

[🇫🇷](https://github.com/warith-harchaoui/video-helper/blob/main/LISEZMOI.md) · [🇬🇧](https://github.com/warith-harchaoui/video-helper/blob/main/README.md)

[![CI](https://github.com/warith-harchaoui/video-helper/actions/workflows/ci.yml/badge.svg)](https://github.com/warith-harchaoui/video-helper/actions/workflows/ci.yml) [![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://github.com/warith-harchaoui/video-helper/blob/main/LICENSE) [![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#) [![Local-first](https://img.shields.io/badge/privacy-local--first-2f6f5e.svg)](#la-promesse)

`Video Helper` fait partie d'une collection de bibliothèques appelée `AI Helpers`, développée pour bâtir des applications d'intelligence artificielle.

[🌍 AI Helpers](https://deraison.ai/ai-helpers)

[![logo](https://raw.githubusercontent.com/warith-harchaoui/video-helper/main/assets/logo.png)](https://deraison.ai/ai-helpers)

Video Helper est une bibliothèque Python qui fournit des fonctions utilitaires pour le traitement de fichiers vidéo. Elle inclut le chargement, la conversion, l'extraction de frames ainsi que la manipulation de formats de sous-titres.

Laissez une [⭐️](https://github.com/warith-harchaoui/video-helper) sur GitHub si mon aide le mérite.

## La promesse

**Local-first, par conception.** video-helper s'exécute entièrement sur votre machine, avec des outils open source (ffmpeg). Vos données ne quittent jamais votre machine : aucune télémétrie, aucun compte, aucun verrouillage cloud. Vous gardez la main sur toute la chaîne. Fait partie de la suite [AI Helpers](https://github.com/warith-harchaoui/ai-helpers) : la souveraineté sur vos données grâce à l'open source local-first.

## Éprouvé en production

video-helper suit la même discipline que le reste de la suite.

Chaque changement passe par l'intégration continue avant d'atteindre `main` ; celle-ci reste au vert, jamais rouge sur `main`. Chaque publication porte une version sémantique (actuellement [`v2.12.0`](https://github.com/warith-harchaoui/video-helper/releases)), puis c'est exactement cette version qui part sur [PyPI](https://pypi.org/project/video-helper/) — ce que vous installez avec `pip` correspond donc à ce qui a été testé.

La bibliothèque s'appuie sur [os-helper](https://github.com/warith-harchaoui/os-helper), le socle commun de la suite pour la journalisation et la gestion de fichiers. Dans l'autre sens, [youtube-helper](https://github.com/warith-harchaoui/youtube-helper) dépend directement de video-helper pour chaque extrait qu'il traite.

Une bibliothèque faite pour être construite dessus, pas pour être essayée.

## Documentation

[💻 Documentation](https://deraison.ai/ai-helpers/docs/video-helper-doc/)

[🗺️ Paysage](https://github.com/warith-harchaoui/video-helper/blob/main/PAYSAGE.md)

[📋 Exemples](https://github.com/warith-harchaoui/video-helper/blob/main/EXEMPLES.md)

## Fonctionnalités
- **Validation vidéo** : `is_valid_video_file`, extension et aller-retour `ffmpeg.probe`.
- **Conversion** : `video_converter`, ré-encodage, rééchantillonnage fps, redimensionnement (avec préservation du ratio), suppression de l'audio.
- **Accès aux frames** : `extract_frames` (générateur avec plage temps/index, stabilisation, échantillonnage) et `dump_frames` (liste → vidéo).
- **Flux optique** : une estimation, pixel par pixel, du mouvement entre deux images (`vx`/`vy`, le déplacement horizontal et vertical de chaque pixel). `iter_frame_optical_flow` enveloppe n'importe quel itérateur de frames BGR avec un flux dense `vx`/`vy`, couleur ou `grayscale=True` (DIS/Farneback gratuits, RAFT via l'extra `[flow]`) ; `extract_optical_flow` est le raccourci fichier vidéo (visualisation `.mp4` ou `.npy` brut) ; `resize_flow` redimensionne le flux par ondelettes, en préservant les discontinuités.
- **Coupe temporelle** : `extract_video_chunk`, `video_duration`.
- **Primitives de pipeline** : `black_video`, `compress_video`, `shrink_video`, `image_loop_to_video`, `concat_videos`, `overlay_image`, `extract_audio_track`, `mux_audio_video`, `burn_subtitles`.
- **Montage à partir d'images fixes** : `images_to_video` (un motif d'images numérotées ou une liste d'images tenues chacune sa durée), `slideshow` (fondus enchaînés, zoom lent, narration décalée, incrustations minutées), `stack_videos` (des parties empilées de haut en bas ou côte à côte), `mix_audio_tracks` (plusieurs pistes, chacune coupée, accélérée puis posée à son instant).
- **Sous-titres** : `srt2vtt` (avec CSS compagnon), `vtt2srt`, `extract_unique_colors` ainsi que la couche de texte minuté : `Cue`, `parse` (lit WebVTT comme SubRip), `write` / `write_vtt` / `write_srt`, `format_timestamp`, `from_centiseconds`, `split_sentences`. Cette couche n'importe ni OpenCV ni ffmpeg-python.
- **Identité de locuteur ancrée sur le visage** (`video_helper.faces`, nécessite l'extra `[faces]`). La diarisation audio seule — segmenter un enregistrement en « qui parle quand » à partir du son — dit qu'une grappe de voix existe, mais pas à quel visage à l'écran elle correspond.

  Ce sous-module répond à la question : il détecte les visages (YuNet), les suit d'une image à l'autre, puis évalue quel visage suivi a un mouvement des lèvres qui colle à l'activité audio d'un locuteur donné. Cette technique porte un nom : la **détection du locuteur actif** (« active-speaker detection », ASD) — repérer qui parle réellement à l'écran, pas seulement quelle voix est sur la piste.

  Les pièces :
  - `FaceDetector` / `FaceRecognizer` — YuNet avec SFace, les enveloppes DNN natives d'OpenCV, sans HuggingFace à l'exécution ;
  - `track_faces` — suivi par recouvrement de boîtes ;
  - `get_engine` — soit une estimation gratuite par mouvement des lèvres, soit le modèle PyTorch précis Light-ASD ;
  - `active_speaker_map` — la mécanique qui relie tout cela : elle échantillonne une poignée de courts extraits au lieu de décoder tout l'enregistrement, en élargissant l'échantillon seulement pour les locuteurs encore incertains.

  La [documentation du module `faces`](https://github.com/warith-harchaoui/video-helper/blob/main/video_helper/faces/__init__.py) donne le tableau complet.

## Comment ça marche

![Comment video-helper fonctionne : une vidéo en entrée, des images et du mouvement en sortie, sans quitter votre machine](https://raw.githubusercontent.com/warith-harchaoui/video-helper/main/assets/diagrams/comment-ca-marche.png)

## Installation

**Prérequis :** **Python 3.10 ou plus récent** et **git**, **ffmpeg**, multiplateforme :

- 🍎 **macOS** ([Homebrew](https://brew.sh)) : `brew install python git ffmpeg`
- 🐧 **Ubuntu/Debian** : `sudo apt update && sudo apt install -y python3 python3-pip git ffmpeg`
- 🪟 **Windows** (PowerShell) : `winget install Python.Python.3.12 Git.Git Gyan.FFmpeg`

On recommande de travailler dans un environnement Python. Si vous ne savez pas comment en créer un : [🥸 Conseils techniques](https://deraison.ai/4ml/#install).

### Depuis PyPI (recommandé)

```bash
# Utilitaires vidéo de base (bibliothèque + CLI)
pip install video-helper

# Surfaces et backends optionnels
pip install "video-helper[pyav]"      # backend de frames PyAV
pip install "video-helper[api]"       # surface HTTP FastAPI
pip install "video-helper[faces]"     # identité de locuteur ancrée sur le visage (YuNet / SFace / Light-ASD)
pip install "video-helper[flow]"      # flux optique RAFT + redimensionnement du flux par ondelettes
pip install "video-helper[torch]"     # destination="torch"
pip install "video-helper[pil]"       # destination="pil"
pip install "video-helper[mcp]"       # outils MCP (tire [api])
```

### Depuis les sources (sans PyPI)

```bash
git clone https://github.com/warith-harchaoui/video-helper.git
cd video-helper
pip install -e .

# Surfaces et backends optionnels
pip install -e ".[pyav]"
pip install -e ".[api]"
```

## Prise en main rapide

Pour le catalogue complet d'exemples, voir [📋 EXEMPLES.md](https://github.com/warith-harchaoui/video-helper/blob/main/EXEMPLES.md).

Exemple : charger, convertir et extraire des frames d'une vidéo. Le paquet ne fournit pas de vidéo d'essai : ffmpeg, dont Video Helper a besoin de toute façon, en fabrique une de dix secondes avec du son.

```bash
ffmpeg -f lavfi -i testsrc=duration=10:size=1920x1080:rate=30 -f lavfi -i sine=duration=10 \
  -shortest -pix_fmt yuv420p example.mp4
```

```python
import os_helper as osh
import video_helper as vh

# Vérifier que le fichier vidéo est valide
video_file = "example.mp4"
valid = vh.is_valid_video_file(video_file)  # True ou False

# Récupérer les dimensions et les détails de la vidéo
details = vh.video_dimensions(video_file)
print(details)
# {'width': 1920, 'height': 1080, 'duration': 10.0, 'frame_rate': 30.0, 'has_sound': True}

# Convertir la vidéo vers un autre format. Aucune fonction d'écriture ne crée
# son dossier de destination : os-helper le crée d'abord.
osh.make_directory("video_tests")
output_video = "video_tests/example_converted.mp4"
vh.video_converter(video_file, output_video, frame_rate=30, width=640, without_sound=True)

# Les images ne seront jamais déformées :
# le ratio d'aspect est préservé même pour width/height arbitraires
# grâce à un padding noir si nécessaire.

# Extraire des frames de la vidéo

start_instant = 5  # secondes
# correspond à start_index = start_instant * frame_rate = 5 * 30 = la 150e frame

end_instant = 10  # secondes
# correspond à end_index = end_instant * frame_rate = 10 * 30 = la 300e frame

frame_step = 5  # prendre une frame sur 5
# soit 1 frame toutes les 5 / frame_rate = 5 / 30 = 0,17 seconde

# Donc on prend 1 frame sur 5 entre la 150e et la 300e.

# Exemple sous forme de liste
frames = list(
    vh.extract_frames(
        video_file, start_instant=start_instant, end_instant=end_instant, frame_step=frame_step
    )
)

# Exemple sous forme de boucle for
for frame in vh.extract_frames(
    video_file, start_instant=start_instant, end_instant=end_instant, frame_step=frame_step
):
    pass  # Remplacer par votre logique de traitement

# Chaque frame est un tableau numpy de forme (height, width, channels)
# avec des valeurs de pixels entre 0 et 255.
```

Un autre exemple concerne les sous-titres.

Convertir des sous-titres SRT en WebVTT avec préservation des couleurs, à partir d'un fichier d'une seule réplique :

```bash
cat > subtitles.srt <<'SRT'
1
00:00:00,000 --> 00:00:02,500
<font color="#ffcc00">Bonjour</font> à tous.
SRT
```

```python
import video_helper as vh

srt_file = "subtitles.srt"
vtt_file = "subtitles.vtt"
css_file = "subtitles.css"

vh.srt2vtt(srt_file, vtt_file, css_file)
```

## Exposition multi-surface

Chaque opération est accessible depuis quatre surfaces : les vingt-et-une
sous-commandes de la CLI répondent une à une aux vingt-et-une routes HTTP, dont les
outils MCP sont l'exact reflet. Les briques de plus bas niveau restent réservées
à la bibliothèque : `dump_frames`, `iter_frame_optical_flow`, `resize_flow`,
`extract_unique_colors`, `hw_vcodec`, `stack_videos`, `mix_audio_tracks`, la
couche de sous-titres `Cue` ainsi que `video_helper.faces`.

| Surface | Installation | Point d'entrée |
| --- | --- | --- |
| Bibliothèque Python | `pip install video-helper` | `import video_helper as vh` |
| CLI | `pip install video-helper` | `video-helper --help` |
| HTTP FastAPI + GUI | `pip install 'video-helper[api]'` | `uvicorn video_helper.api:app` |
| MCP | `pip install 'video-helper[mcp]'` | `video-helper-mcp` (même app + `/mcp`) |

L'application FastAPI sert aussi une **interface graphique minimale**
(« video bench ») à `GET /gui` (et `GET /` y redirige) : déposez un clip,
choisissez une opération, exécutez-la contre les mêmes endpoints HTTP,
prévisualisez l'entrée et la sortie dans un lecteur `<video>` / `<img>`
intégré au navigateur, puis téléchargez le résultat. C'est une page
autonome unique (Tailwind via CDN + JS vanilla, sans étape de build)
définie dans `video_helper/gui.py`.

```bash
pip install 'video-helper[api]'
uvicorn video_helper.api:app --port 8000
# ouvrez http://localhost:8000/gui  (ou simplement http://localhost:8000/)
```

Le `Dockerfile` à la racine embarque `.[api,pyav]` par défaut sur
`python:3.11-slim` avec `ffmpeg` et `libass` : un `docker build && docker run -p 8000:8000` donne immédiatement les surfaces HTTP + GUI.

Pour le catalogue exhaustif de ce qui déclenche chaque opération
(formulations en langage naturel, commandes, fonctions, types de
fichiers), voir [TRIGGERS.md](https://github.com/warith-harchaoui/video-helper/blob/main/TRIGGERS.md).

La page parle **français et anglais**. `GET /gui?lang=fr|en` choisit la langue, un drapeau dans l'en-tête bascule de l'une à l'autre, puis un code qu'aucun catalogue ne porte retombe sur la langue par défaut au lieu d'échouer.

L'anglais est la source, écrite dans le balisage lui-même. Le français vit dans [`video_helper/locales/fr/LC_MESSAGES/video_helper.po`](https://github.com/warith-harchaoui/video-helper/blob/main/video_helper/locales/fr/LC_MESSAGES/video_helper.po), un catalogue `gettext` standard lu par `os_helper.Catalog` — le chargeur partagé par la suite — si bien qu'un traducteur travaille dans le format que tous les outils de traduction parlent déjà, sur de vraies phrases plutôt que sur des noms de clés.

Une chaîne que le catalogue français n'a pas rattrapée s'affiche en anglais
lisible plutôt qu'en clé. Le risque est l'image inverse : reformulez l'anglais
et son entrée française devient orpheline. Les tests donnent donc chaque chaîne
source à `Catalog.problems`, qui fait échouer la construction au lieu de
laisser la page se dé-traduire à moitié. Modifiez le `.po`, puis recompilez par
`python -c "import os_helper as osh; osh.compile_catalogs('video_helper/locales')"`.

Les libellés de paramètres restent volontairement dans une seule langue :
chacun nomme le champ que la requête porte vraiment.

Voir [GUI.md](https://github.com/warith-harchaoui/video-helper/blob/main/GUI.md) pour la feuille de route vers une GUI plus riche
(canvas de recette, comparateur frame-first, zone de dépôt par lots ;
le bench minimal `/gui` ci-dessus en est la première étape).

### En tant que skill d'agent

`skills/video-helper/` empaquette video-helper comme **skill Claude** *et* skill
**OpenCode**, pour qu'un agent puisse s'en saisir à votre place. Voir
[`skills/README.md`](https://github.com/warith-harchaoui/video-helper/blob/main/skills/README.md) pour l'installer (liens
symboliques vers `~/.claude/skills/` et `~/.opencode/skills/`) et
[`TRIGGERS.md`](https://github.com/warith-harchaoui/video-helper/blob/main/TRIGGERS.md) pour le catalogue exhaustif des
déclencheurs — `scripts/check_triggers.py` maintient la description du skill
alignée dessus ; la suite de tests échoue si une capacité cesse d'être
nommée.

## Variables d'environnement

| Variable | Défaut | Effet |
| --- | --- | --- |
| `VIDEO_HELPER_HOST` / `VIDEO_HELPER_PORT` | `127.0.0.1` / `8002` | Adresse d'écoute de `video-helper-mcp`. |
| `VIDEO_HELPER_MAX_THREADS` | `4` | `-threads` de ffmpeg sur les encodages lourds, pour que plusieurs conversions simultanées ne saturent pas les cœurs. |
| `VIDEO_HELPER_FFMPEG_LOCK` | `video_helper_ffmpeg_encode.lock` dans le dossier temporaire du système (`tempfile.gettempdir()`) | Verrou de fichier qui sérialise les encodages lourds entre processus. Tous les processus de la machine doivent utiliser le même chemin. |
| `VIDEO_HELPER_RW_TIMEOUT` | `60` (secondes) | Durée pendant laquelle une lecture réseau de ffmpeg peut rester bloquée sur une URL avant d'abandonner ; `0` désactive la limite. |
| `VIDEO_HELPER_MODEL_DIR` | `~/.cache/ai-helpers/models` | Cache des poids de `video_helper.faces`. |
| `AI_HELPERS_MODEL_BASE_URL` | le miroir de la suite | Première source essayée pour les poids des visages, avant les sources amont. |
| `NH_ASD_DEVICE` | `auto` | Matériel de Light-ASD : `cpu`, `cuda`, `mps` ou `auto` (CUDA, puis MPS, puis CPU). |
| `NH_FACES_MAX_HEIGHT` | `720` | Les images sont réduites à cette hauteur avant la détection de visages. |
| `PYTORCH_ENABLE_MPS_FALLBACK` | mis à `1` à l'import | Laisse les quelques opérations PyTorch sans noyau MPS tourner sur CPU ; un `0` explicite l'emporte. |

## Référence d'API

| Fonction | Signature | Description |
| --- | --- | --- |
| `is_valid_video_file` | `(video_file: str) -> bool` | Vrai si le fichier existe, a une extension vidéo reconnue et que `ffmpeg.probe` y trouve un flux vidéo. Une URL HTTP(S) renvoie `True` sans être téléchargée ; une URL fautive échoue plus tard, dans ffmpeg. |
| `video_dimensions` | `(video_file: str, http_headers: dict \| None = None) -> dict` | Retourne `{width, height, duration, frame_rate, has_sound}` via `ffmpeg.probe`. `video_file` accepte une URL ; `http_headers` transmet les en-têtes à ffprobe pour les URL qui en ont besoin. |
| `video_duration` | `(input_video: str) -> float` | Durée en secondes (wrapper léger sur `video_dimensions`). |
| `video_converter` | `(input_video, output_video=None, frame_rate=None, width=None, height=None, without_sound=False)` | Ré-encode avec fps optionnel, redimensionnement (padding noir préservant le ratio quand width et height sont fournis) et suppression de l'audio. |
| `extract_frames` | `(video_path, start_index=None, end_index=None, start_instant=None, end_instant=None, stabilize=False, frame_step=1, frame_interval=None, frame_indices=None, frame_times=None, backend="auto", hwaccel=None, http_headers=None, output_width=None, output_height=None, pad_color="black", destination="numpy", device="cpu", batch_size=None, layout="image") -> Iterator` | Dispatcher multi-backend (VidGear / PyAV / ffmpeg-pipe). `destination` : `"numpy"` (HWC BGR), `"torch"` (CHW RGB) ou `"pil"` (PIL.Image RGB, `size=(W, H)`). `batch_size`+`layout` produisent NHWC/NCHW ou THWC/CTHW. `frame_indices`/`frame_times` = accès clairsemé via le seek par keyframes de PyAV. `http_headers` transmet User-Agent/Referer/Cookie à PyAV / ffmpeg-pipe (nécessaire pour YouTube live résolu par yt-dlp, contenus members-only, contenus age-gated). `output_width`+`output_height` → taille exacte avec letterbox/pillarbox `pad_color` ; l'un des deux seul → mise à l'échelle avec préservation du ratio. `pad_color="transparent"` n'est pas encore implémenté : il lève une erreur, une sortie à 4 canaux (BGRA/RGBA) serait nécessaire et casserait le contrat `(H, W, 3)` sur chaque destination. Voir [SPEED_ANALYSIS.md](https://github.com/warith-harchaoui/video-helper/blob/main/SPEED_ANALYSIS.md) et [EXEMPLES.md](https://github.com/warith-harchaoui/video-helper/blob/main/EXEMPLES.md#3-accès-aux-frames). |
| `dump_frames` | `(frames_list, output_movie, fps=30)` | Écrit une liste de frames BGR (convention OpenCV, identique à ce que `extract_frames` produit) dans un fichier vidéo. |
| `extract_video_chunk` | `(input_video, sample_start, sample_end, output_video, *, copy=False)` | Coupe temporelle de `sample_start` à `sample_end` (secondes). `copy=True` copie le flux au lieu de ré-encoder : rapide et sans perte, mais l'exactitude à la frame près exige que chaque frame de l'entrée soit déjà une image clé. |
| `black_video` | `(duration, width, height, output_video, frame_rate=30, *, crf=20, preset="medium")` | Génère une vidéo noire silencieuse. Les dimensions impaires sont arrondies au pair inférieur. |
| `compress_video` | `(input_video, output_video=None, *, target_size_mb=97.0, audio_bitrate="128k", vcodec="libx265", min_video_bitrate_kbps=200, overwrite=True) -> str` | Encodage ffmpeg en deux passes qui résout le bitrate vidéo nécessaire pour atteindre `target_size_mb` étant donné la durée de la source, puis encode à ce bitrate. Par défaut HEVC (`libx265`) tagué `hvc1` (le tag `hev1` par défaut de ffmpeg n'est pas reconnu par QuickTime/les lecteurs Apple) avec `+faststart`. Conçu pour "le fichier compressé intégré dans un lecteur vidéo web", pas pour un master d'archive. Passez `vcodec="hevc_videotoolbox"` sur macOS pour un gain de vitesse important (HEVC matériel en une passe) au prix d'un léger coût qualité/bit ou `vcodec="copy"` pour ne pas ré-encoder et simplement remuxer (plus `+faststart`) quand la source est déjà assez petite. |
| `shrink_video` | `(input_video, output_video=None, *, vcodec="auto", min_vmaf=95.0, min_vmaf_p1=90.0, max_ratio=0.85, quality=None, vmaf_windows=4, vmaf_window_seconds=8.0, threads=1, overwrite=True) -> dict` | Le contrat inverse de `compress_video` : la qualité est fixée, pas la taille. Ré-encode en HEVC (`hvc1`, `+faststart`) et n'écrit la sortie que si elle pèse au plus `max_ratio` de l'original, obtient un VMAF ≥ `min_vmaf` (moyenne) et ≥ `min_vmaf_p1` (image du 1er centile) face à lui ; il garde aussi la durée et les pistes audio. Le réglage de qualité s'adapte à chaque fichier. `vcodec="auto"` prend `hevc_videotoolbox` sur macOS (rapide, ~0,1 cœur), sinon `libx265`. Renvoie un rapport : `decision` vaut `"shrunk"` ou `"kept"` (avec une `reason` : déjà en HEVC, gain trop faible, fidélité insuffisante…). Demande un ffmpeg avec `libvmaf` ; `vmaf_score` et `has_libvmaf` sont exportées aussi. |
| `image_loop_to_video` | `(image, duration, output_video, frame_rate=30, width=None, height=None, *, crf=20, preset="medium")` | Boucle une image fixe en vidéo silencieuse ; letterboxing optionnel. |
| `images_to_video` | `(images, output_video, frame_rate=30, *, output_frame_rate=None, crf=18, preset="medium", audio=None, audio_bitrate="160k", duration=None)` | `images` est un motif d'images (`"f%04d.png"`, lu à `frame_rate`) ou une liste de paires `(image, secondes)`. Audio AAC optionnel dès 0, coupe optionnelle à `duration`. H.264 `yuv420p`, `+faststart`. |
| `slideshow` | `(slides, output_video, *, transition="fade", transition_duration=0.5, zoom=None, size=None, frame_rate=30, audio=None, audio_delay=0.0, overlays=None, crf=18, preset="slow", audio_bitrate="160k") -> float` | Des slides `(image, secondes)` liées par `xfade`, chacune entrant quand le temps de la précédente est écoulé. `zoom=0.04` ajoute un zoom lent centré, rendu à `size`. La narration démarre après `audio_delay`, complétée de silence ou coupée à la longueur de la vidéo. `overlays` sont des `(png, début, fin, x, y)` affichés dans leur fenêtre seulement. Renvoie la durée en secondes. |
| `stack_videos` | `(inputs, output_video, *, axis="vertical", frame_rate=30, duration=None, audio=None, crf=18, preset="medium", audio_bitrate="160k") -> float` | Empile des vidéos, des images fixes (bouclées) et des listes `(image, secondes)` par `vstack` ou `hstack`. Une partie qui finit tôt garde sa dernière image. |
| `mix_audio_tracks` | `(tracks, output_audio, *, duration=None, sample_rate=None)` | Mélange des `AudioTrack(path, delay=0, start=None, end=None, tempo=1)` (ou des chemins nus) sans la baisse de niveau que `amix` applique par défaut. |
| `concat_videos` | `(input_videos, output_video, reencode=True, frame_rate=None, *, crf=20, preset="medium")` | Concatène des clips bout-à-bout via le demuxer concat de ffmpeg. |
| `overlay_image` | `(input_video, image, output_video, x="0", y="0", scale_width=None, start=None, end=None, *, crf=20, preset="medium")` | Superpose un PNG/JPG (alpha supporté) ; `x` / `y` acceptent des expressions ffmpeg pour un mouvement temporel. `start` / `end` la limitent à une fenêtre de temps. |
| `extract_audio_track` | `(input_video, output_audio, sample_rate=44100, channels=2, encoding="pcm_s16le")` | Extrait le flux audio d'un fichier vidéo. |
| `mux_audio_video` | `(input_video, input_audio, output_video, audio_codec="aac", audio_bitrate="192k", shortest=False, delay=None)` | Remplace la piste audio d'une vidéo (souvent silencieuse). `delay` fait démarrer l'audio plus tard, complété de silence jusqu'à la fin de la vidéo. |
| `burn_subtitles` | `(input_video, subtitles_file, output_video, force_style=None, *, crf=20, preset="medium")` | Incruste des `.srt` / `.vtt` / `.ass` / `.ssa` dans les frames (requiert ffmpeg compilé avec libass). |
| `srt2vtt` | `(srt_file_path, vtt_file_path=None, css_file_path=None)` | Convertit SRT → WebVTT en sortant les balises `<font color>` dans un fichier CSS compagnon. |
| `extract_unique_colors` | `(srt_file_path: str) -> Set[str]` | Ensemble des couleurs hexadécimales uniques trouvées dans les balises `<font color>` d'un SRT. |
| `hw_vcodec` | `(software: str, hardware: str) -> str` | Renvoie `hardware` (par exemple `"hevc_videotoolbox"`) sur macOS quand `ffmpeg -encoders` le liste, sinon `software`. Une sonde en échec retombe sur `software` au lieu de lever. |
| `vtt2srt` | `(vtt_file_path, srt_file_path=None) -> str` | Convertit WebVTT → SubRip ; une balise de voix `<v Nom>` devient un préfixe `Nom:`. Renvoie le chemin écrit (par défaut `<base>.srt` à côté de l'entrée). |
| `Cue` | `(start, end, text, speaker=None, identifier=None)` | Un sous-titre minuté. Les retours à la ligne de `text` sont conservés : c'est là qu'un lecteur coupe les lignes. |
| `parse` | `(text: str) -> list[Cue]` | Lit un document WebVTT ou SubRip en cues, dans l'ordre chronologique. |
| `write` | `(cues, output_path=None, *, subtitle_format="", voices=True) -> str` | Rend les cues en WebVTT ou SubRip, l'extension de sortie choisissant le format (`subtitle_format="vtt"`/`"srt"` quand il n'y a pas de chemin), puis les écrit si un chemin est donné. |
| `write_vtt` / `write_srt` | `(cues, *, voices=True) -> str` / `(cues) -> str` | Rend un format en chaîne. `voices=False` retire les balises `<v Nom>`, pour une piste de sous-titres traduite. |
| `format_timestamp` | `(seconds: float, *, srt=False) -> str` | `HH:MM:SS.mmm` (WebVTT) ou `HH:MM:SS,mmm` (SubRip) ; une valeur négative est ramenée à zéro. |
| `from_centiseconds` | `(value: int) -> float` | Horodatage whisper.cpp (unités de 10 ms) → secondes. |
| `split_sentences` | `(text: str) -> list[str]` | Une entrée par phrase ; décimaux, initiales, points de suspension et l'ensemble bilingue `ABBREVIATIONS` restent entiers. |
| `iter_frame_optical_flow` | `(frames: Iterator[np.ndarray], *, method="dis", dis_preset="fast", raft_variant="small", device="cpu", clip_flow=None, grayscale=False, output_width=None, output_height=None, wavelet="db2") -> Iterator[np.ndarray]` | Enveloppe n'importe quel itérateur de frames `(H, W, 3)` BGR (sortie d'`extract_frames` ou une source live comme `capture_helper.iter_camera_frames`) et réémet des tableaux `(H, W, 5)` float32 (frame + flux dense `vx`/`vy` vs la frame précédente) ou `(H, W, 3)` avec `grayscale=True` (intensité + flux). `method="dis"`/`"farneback"` sans dépendance supplémentaire ; `method="raft"` et `output_width`/`output_height` (redimensionnement par ondelettes via `resize_flow`) nécessitent l'extra `[flow]`. |
| `extract_optical_flow` | `(input_video, output_path=None, *, method="dis", dis_preset="fast", raft_variant="small", device="cpu", clip_flow=None, start_instant=None, end_instant=None, frame_step=1, frame_interval=None, fps=None, output_width=None, output_height=None, wavelet="db2", overwrite=True) -> str` | Raccourci niveau fichier : exécute `extract_frames` → `iter_frame_optical_flow` et écrit le résultat. Le type de sortie est déduit de l'extension d'`output_path` : `.npy` (tableau brut `(T, H, W, 2)` float32) ou autre chose (par défaut `.mp4`, une vidéo de visualisation HSV). |
| `resize_flow` | `(flow: np.ndarray, output_width: int, output_height: int, *, wavelet="db2") -> np.ndarray` | Redimensionne un champ de flux `(H, W, 2)` `vx`/`vy` via décomposition en ondelettes plutôt qu'une simple interpolation bilinéaire/bicubique, évitant d'étaler les discontinuités de mouvement lors du redimensionnement et rééchelonne correctement la *magnitude* du flux par le facteur de redimensionnement spatial. Nécessite l'extra `[flow]` (`PyWavelets`). |

Par défaut les frames sont des `numpy.ndarray` BGR de forme `(H, W, 3)` avec des valeurs de pixels dans `[0, 255]`. Voir [EXEMPLES.md → Destination](https://github.com/warith-harchaoui/video-helper/blob/main/EXEMPLES.md#destination--numpy-torch-ou-pil) pour la table complète forme × colorimétrie incluant torch (CHW/NCHW/CTHW RGB) et PIL (RGB, `size=(W, H)`).

## Auteur
 - [Warith HARCHAOUI](https://linkedin.com/in/warith-harchaoui)

## Remerciements
Remerciements chaleureux à [Mohamed Chelali](https://mchelali.github.io) et [Bachir Zerroug](https://www.linkedin.com/in/bachirzerroug) pour nos échanges fructueux.

## Licence

Ce projet est distribué sous licence BSD-3-Clause : voir le fichier [LICENSE](https://github.com/warith-harchaoui/video-helper/blob/main/LICENSE) pour les détails.
