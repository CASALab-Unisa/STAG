import os
import json
from ..config import EVAL_PROMPT

def prepare_audio_input(dataset_path: str, processed_input: str = '') -> list:
    """
    Load AudioCaps + AudioSet strongly-labeled dataset.

    Expected layout:
        dataset_path/
            audio/           ← .wav files named by YouTube ID
            annotations.json ← list of {ytid, captions, events: [{label,start,end}]}
            categories.json  ← {class_name: class_id}  (AudioSet 527 classes)
    """
    if processed_input:
        return json.load(open(os.path.join(dataset_path, processed_input)))

    categories  = json.load(open(os.path.join(dataset_path, 'categories.json')))
    annotations = json.load(open(os.path.join(dataset_path, 'annotations.json')))

    default_prompt = EVAL_PROMPT
    input_data = []

    for item in annotations:
        ytid       = item['ytid']
        audio_path = os.path.join(dataset_path, 'audio', ytid + '.wav')
        if not os.path.exists(audio_path):
            continue
        input_data.append([
            audio_path,
            default_prompt,
            item['captions'],
            item.get('events', []),
            categories,
        ])

    return input_data


def prepare_audiotime_input(dataset_path: str) -> list:
    """
    Load AudioTime-test dataset.

    Expected layout:
        dataset_path/
            audio/                  ← .wav / .mp3 files named by sample ID
            ordering_captions.json  ← {sample_id: {event, caption}}
    """
    json_path = os.path.join(dataset_path, "ordering_captions.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Missing {json_path}")

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Build category mapping from all unique class names
    unique_classes = set()
    for sample in data.values():
        events = sample.get("event", {})
        if isinstance(events, dict):
            unique_classes.update(events.keys())

    categories = {cls: i + 1 for i, cls in enumerate(sorted(unique_classes))}
    input_data = []
    default_prompt = EVAL_PROMPT

    for sample_id, sample_data in data.items():
        for ext in (".wav", ".mp3"):
            audio_path = os.path.join(dataset_path, "audio", sample_id + ext)
            if os.path.exists(audio_path):
                break
        else:
            continue

        caption     = sample_data.get("caption", "")
        events_dict = sample_data.get("event", {})

        temporal_annotations = []
        if isinstance(events_dict, dict):
            for cls_name, intervals in events_dict.items():
                if isinstance(intervals, list):
                    for iv in intervals:
                        if len(iv) == 2:
                            temporal_annotations.append({
                                "label": cls_name,
                                "start": float(iv[0]),
                                "end":   float(iv[1]),
                            })

        input_data.append([
            audio_path,
            default_prompt,
            [caption] if caption else [],
            temporal_annotations,
            categories,
        ])

    return input_data

def prepare_audiogrounding_input(json_path: str) -> list:
    """
    Load AudioGrounding dataset format.
    Expected layout: json_path points to test.json
                     adjacent audio/ directory with .wav files
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Missing {json_path}")

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    unique_phrases = set()
    for item in data:
        for p in item.get('phrases', []):
            unique_phrases.add(p['phrase'])
    
    categories = {p: i+1 for i, p in enumerate(sorted(unique_phrases))}

    input_data = []
    default_prompt = EVAL_PROMPT
    dataset_dir = os.path.dirname(json_path)

    for item in data:
        audio_id = item.get('audio_id', '')
        if not audio_id:
            continue
            
        found = False
        audio_path = os.path.join(dataset_dir, 'audio', audio_id)
        if not audio_path.endswith('.wav'):
            audio_path += '.wav'
            
        if os.path.exists(audio_path):
            found = True
        else:
            base_id = audio_id if audio_id.endswith('.wav') else audio_id + '.wav'
            for sub in ['test', 'train', 'val', 'test/audio', 'train/audio', 'val/audio']:
                p = os.path.join(dataset_dir, 'audio', sub, base_id)
                if os.path.exists(p):
                    audio_path = p
                    found = True
                    break
                    
        if not found:
            continue

        caption = item.get('tokens', '')
        events = []
        for p in item.get('phrases', []):
            label = p.get('phrase', '')
            for seg in p.get('segments', []):
                if len(seg) >= 2:
                    events.append({
                        "label": label,
                        "start": float(seg[0]),
                        "end": float(seg[1])
                    })
        
        input_data.append([
            audio_path,
            default_prompt,
            [caption] if caption else [],
            events,
            categories,
        ])

    return input_data


def prepare_audioset_strong_input(json_path: str) -> list:
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Missing {json_path}")

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    unique_classes = set()
    for item in data:
        for ev in item.get('events', []):
            unique_classes.add(ev.get('event_name', ''))
    
    categories = {cls: i+1 for i, cls in enumerate(sorted(unique_classes)) if cls}

    input_data = []
    default_prompt = EVAL_PROMPT
    dataset_dir = os.path.dirname(json_path)

    for item in data:
        video_id = item.get('video_id', '')
        if not video_id:
            continue
            
        audio_path = os.path.join(dataset_dir, 'audio', video_id + '.wav')
        if not os.path.exists(audio_path):
            continue

        caption = ", ".join(item.get('human_labels', []))
        events = []
        for ev in item.get('events', []):
            events.append({
                "label": ev.get('event_name', ''),
                "start": float(ev.get('start', 0.0)),
                "end": float(ev.get('end', 0.0))
            })
        
        input_data.append([
            audio_path,
            default_prompt,
            [caption] if caption else [],
            events,
            categories,
        ])

    return input_data


def prepare_tacos_input(csv_path: str) -> list:
    import csv
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}")

    dataset_dir = os.path.dirname(csv_path)
    weak_path = os.path.join(dataset_dir, 'annotations_weak.csv')
    strong_path = os.path.join(dataset_dir, 'annotations_strong.csv')

    filenames = set()
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader) # skip header
        for row in reader:
            if row: filenames.add(row[0])
    filenames = sorted(filenames)  # deterministic order across runs

    weak_data = {}
    with open(weak_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) >= 2 and row[0] in filenames:
                weak_data[row[0]] = row[1]

    strong_data = {}
    unique_classes = set()
    with open(strong_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) >= 4 and row[0] in filenames:
                fname, txt, onset, offset = row[0], row[1], float(row[2]), float(row[3])
                if fname not in strong_data:
                    strong_data[fname] = []
                strong_data[fname].append({
                    "label": txt,
                    "start": onset,
                    "end": offset
                })
                unique_classes.add(txt)

    categories = {cls: i+1 for i, cls in enumerate(sorted(unique_classes))}
    input_data = []
    default_prompt = EVAL_PROMPT

    for fname in filenames:
        audio_path = os.path.join(dataset_dir, 'audio', fname)
        if not os.path.exists(audio_path):
            continue
            
        caption = weak_data.get(fname, "")
        events = strong_data.get(fname, [])
        
        input_data.append([
            audio_path,
            default_prompt,
            [caption] if caption else [],
            events,
            categories,
        ])

    return input_data


def load_dataset(dataset_path: str, dataset_type: str = 'auto') -> list:
    """Return input_data list for the given dataset, auto-detecting type if needed."""
    if dataset_type == 'auto':
        if 'AudioTime' in dataset_path or 'audiotime' in dataset_path.lower():
            dataset_type = 'audiotime'
        elif 'AudioGrounding' in dataset_path or 'audiogrounding' in dataset_path.lower():
            dataset_type = 'audiogrounding'
        elif 'TACOS' in dataset_path or 'tacos' in dataset_path.lower():
            dataset_type = 'tacos'
        elif dataset_path.endswith('.json'):
            dataset_type = 'audioset_strong'
        else:
            dataset_type = 'audiocaps'

    if dataset_type == 'audiotime':
        return prepare_audiotime_input(dataset_path)
    elif dataset_type == 'audiogrounding':
        return prepare_audiogrounding_input(dataset_path)
    elif dataset_type == 'tacos':
        return prepare_tacos_input(dataset_path)
    elif dataset_type == 'audioset_strong':
        return prepare_audioset_strong_input(dataset_path)
    else:
        return prepare_audio_input(dataset_path)
