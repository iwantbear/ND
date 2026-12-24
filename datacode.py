# Data loading code for each dataset
# ------------------------------------------------------------------
# Train, Dev, Eval = ASVspoof 2019 LA
# datautils.py - only fix gen_Spoof_19_list
def gen_Spoof_19_list(dir_meta, is_train=False, is_eval=False):
    d_meta = {}
    file_list = []
    with open(dir_meta, "r") as f:
        l_meta = f.readlines()

    if is_train:
        for line in l_meta:
            parts = line.strip().split()
            if len(parts) < 5:
                print(f"Incorrect line: {line}")
                continue
            key = parts[1]
            label = parts[4]
            file_list.append(key)
            d_meta[key] = 1 if label == "bonafide" else 0
        return d_meta, file_list

    elif is_eval:
        for line in l_meta:
            parts = line.strip().split()
            if len(parts) < 5:
                print(f"Incorrect line: {line}")
                continue
            key = parts[1]
            file_list.append(key)
        return file_list

    else:  # dev
        for line in l_meta:
            parts = line.strip().split()
            if len(parts) < 5:
                print(f"Incorrect line: {line}")
                continue
            key = parts[1]
            label = parts[4]
            file_list.append(key)
        return file_list
# ------------------------------------------------------------------
# Train, Dev = ASVspoof 2019 LA, Eval = ASVspoof 2021 LA/DF
# datautils.py - Fix AudioTestDataset, Add gen_Spoof_21_list and Add read_audio function
import subprocess
def read_audio(path, sr=16000):
    try:
        X, _ = sf.read(path)
    except Exception:
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path,
             "-f", "s16le", "-ac", "1", "-ar", str(sr), "-"],
            stdout=subprocess.PIPE, check=True
        ).stdout
        X = np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0
    return X

class AudioTestDataset(Dataset):
    def __init__(self, list_IDs, base_dir, cut=64600, ext="flac"):
        self.list_IDs = list_IDs
        self.base_dir = base_dir
        self.cut = cut
        self.ext = ext

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        X = read_audio(str(self.base_dir / f"{key}.{self.ext}"))

        if X.shape[-1] < self.cut:
            X = np.tile(X, int(self.cut / X.shape[-1]) + 1)[:self.cut]
        elif X.shape[-1] > self.cut:
            X = X[:self.cut]

        x_inp = Tensor(X)
        return x_inp, key

def gen_Spoof_21_list(dir_meta, is_train=False, is_eval=False):
    d_meta = {}
    file_list = []
    with open(dir_meta, "r") as f:
        l_meta = f.readlines()

    if is_train:
        for line in l_meta:
            parts = line.strip().split()
            if len(parts) < 5:
                print(f"Incorrect line: {line}")
                continue
            key = parts[1]
            label = parts[4]
            file_list.append(key)
            d_meta[key] = 1 if label == "bonafide" else 0
        return d_meta, file_list

    elif is_eval:
        for line in l_meta:
            parts = line.strip().split()
            if not parts:
                continue
            key = parts[1] if len(parts) > 1 else parts[0]   # subset.txt: 2번째 열 / trl.txt: ID만 있는 경우
            file_list.append(key)
        return file_list

    else:  # dev
        for line in l_meta:
            parts = line.strip().split()
            if len(parts) < 5:
                print(f"Incorrect line: {line}")
                continue
            key = parts[1]
            label = parts[4]
            file_list.append(key)
        return file_list
# ------------------------------------------------------------------
# Train, Dev = ASVspoof 2019 LA, Eval = In-the-Wild
# datautils.py - Add gen_Spoof_itw_list, AudioTestDataset_ITW
class AudioTestDataset_ITW(Dataset):
    def __init__(self, list_IDs, base_dir, cut=64600):
        self.list_IDs = list_IDs
        self.base_dir = base_dir
        self.cut = cut

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        X, _ = sf.read(str(self.base_dir / key))  # key에 .wav 포함되어 있으므로 그대로 사용

        if X.shape[-1] < self.cut:
            X = np.tile(X, int(self.cut / X.shape[-1]) + 1)[:self.cut]
        elif X.shape[-1] > self.cut:
            X = X[:self.cut]

        x_inp = Tensor(X)
        return x_inp, key

def gen_Spoof_itw_list(dir_meta, is_train=False, is_eval=False):
    d_meta = {}
    file_list = []
    with open(dir_meta, "r") as f:
        l_meta = f.readlines()

    if is_train:
        for line in l_meta:
            parts = line.strip().split()
            if len(parts) < 5:
                print(f"Incorrect line: {line}")
                continue
            key = parts[1]
            label = parts[4]
            file_list.append(key)
            d_meta[key] = 1 if label == "bonafide" else 0
        return d_meta, file_list

    elif is_eval:
        for line in l_meta[1:]:      
            parts = line.strip().split(",")
            if len(parts) < 3:
                print(f"Incorrect line: {line}")
                continue
            key = parts[0]           
            if not key:
                continue
            file_list.append(key)
        return file_list

    else:  # dev
        for line in l_meta:
            parts = line.strip().split()
            if len(parts) < 5:
                print(f"Incorrect line: {line}")
                continue
            key = parts[1]
            label = parts[4]
            file_list.append(key)
            d_meta[key] = 1 if label == "bonafide" else 0
        return d_meta, file_list
# ------------------------------------------------------------------
# Train, Dev, Eval = partialSpoof
# datautils.py - fix gen_Spoof_ps_list, AudioTrainDataset, AudioTestDataset
class AudioTrainDataset(Dataset):
    def __init__(self, list_IDs, labels, base_dir, cut=64600, ext="flac"):
        self.list_IDs = list_IDs
        self.labels = labels
        self.base_dir = base_dir
        self.cut = cut
        self.ext = ext
        
    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        X, _ = sf.read(str(self.base_dir / f"{key}.{self.ext}"))

        if X.shape[-1] < self.cut:
            X = np.tile(X, int(self.cut / X.shape[-1]) + 1)[:self.cut]
        elif X.shape[-1] > self.cut:
            X = X[:self.cut]

        x_inp = Tensor(X)
        y = self.labels[key]
        return x_inp, y


class AudioTestDataset(Dataset):
    def __init__(self, list_IDs, base_dir, cut=64600, ext="flac"):
        self.list_IDs = list_IDs
        self.base_dir = base_dir
        self.cut = cut
        self.ext = ext
        
    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        X, _ = sf.read(str(self.base_dir / f"{key}.{self.ext}"))

        if X.shape[-1] < self.cut:
            X = np.tile(X, int(self.cut / X.shape[-1]) + 1)[:self.cut]
        elif X.shape[-1] > self.cut:
            X = X[:self.cut]

        x_inp = Tensor(X)
        return x_inp, key


def gen_Spoof_ps_list(dir_meta, is_train=False, is_eval=False):
    d_meta = {}
    file_list = []
    with open(dir_meta, "r") as f:
        l_meta = f.readlines()

    if is_train:
        for line in l_meta:
            parts = line.strip().split()
            if len(parts) < 5:
                print(f"Incorrect line: {line}")
                continue
            key = parts[1]
            label = parts[4]
            file_list.append(key)
            d_meta[key] = 1 if label == "bonafide" else 0
        return d_meta, file_list

    elif is_eval:
        for line in l_meta:
            parts = line.strip().split()
            if len(parts) < 5:
                print(f"Incorrect line: {line}")
                continue
            key = parts[1]
            file_list.append(key)
        return file_list

    else:  # dev
        for line in l_meta:
            parts = line.strip().split()
            if len(parts) < 5:
                print(f"Incorrect line: {line}")
                continue
            key = parts[1]
            label = parts[4]
            file_list.append(key)
        return file_list