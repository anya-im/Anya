import os
import csv
import fasttext
import torch
import marisa_trie
from typing import Optional
from logging import getLogger
from tqdm import tqdm
from .model import AnyaLM
from .pb import AnyaWord, AnyaWords


def _get_tqdm_bar(file_path):
    with open(file_path) as f:
        reader = csv.reader(f, delimiter=",")
        bar = tqdm(total=sum(1 for _ in reader))
    return bar


class AnyaDicPosId:
    def __init__(self):
        self._pos_ids = [
            "PAD",
            "名詞.普通名詞.一般.*",
            "名詞.普通名詞.サ変可能.*",
            "名詞.普通名詞.形状詞可能.*",
            "名詞.普通名詞.サ変形状詞可能.*",
            "名詞.普通名詞.副詞可能.*",
            "名詞.普通名詞.助数詞可能.*",
            "名詞.固有名詞.一般.*",
            "名詞.固有名詞.人名.一般",
            "名詞.固有名詞.人名.姓",
            "名詞.固有名詞.人名.名",
            "名詞.固有名詞.地名.一般",
            "名詞.固有名詞.地名.国",
            "名詞.数詞.*.*",
            "名詞.助動詞語幹.*.*",
            "代名詞.*.*.*",
            "形状詞.一般.*.*",
            "形状詞.タリ.*.*",
            "形状詞.助動詞語幹.*.*",
            "連体詞.*.*.*",
            "副詞.*.*.*",
            "接続詞.*.*.*",
            "感動詞.一般.*.*",
            "感動詞.フィラー.*.*",
            "動詞.一般.*.*",
            "動詞.非自立可能.*.*",
            "形容詞.一般.*.*",
            "形容詞.非自立可能.*.*",
            "助動詞.*.*.*",
            "助詞.格助詞.*.*",
            "助詞.副助詞.*.*",
            "助詞.係助詞.*.*",
            "助詞.接続助詞.*.*",
            "助詞.終助詞.*.*",
            "助詞.準体助詞.*.*",
            "接頭辞.*.*.*",
            "接尾辞.名詞的.一般.*",
            "接尾辞.名詞的.サ変可能.*",
            "接尾辞.名詞的.形状詞可能.*",
            "接尾辞.名詞的.副詞可能.*",
            "接尾辞.名詞的.助数詞.*",
            "接尾辞.形状詞的.*.*",
            "接尾辞.動詞的.*.*",
            "接尾辞.形容詞的.*.*",
            "記号.一般.*.*",
            "記号.文字.*.*",
            "補助記号.一般.*.*",
            "補助記号.句点.*.*",
            "補助記号.読点.*.*",
            "補助記号.括弧開.*.*",
            "補助記号.括弧閉.*.*",
            "補助記号.ＡＡ.一般.*",
            "補助記号.ＡＡ.顔文字.*",
            "空白.*.*.*",
            "BOS.*.*.*",
            "EOS.*.*.*",
            "UNK.*.*.*"
        ]

    @property
    def pos_id_size(self):
        return len(self._pos_ids)

    @property
    def bos_id(self):
        return self.get_pos_id(("BOS", "*", "*", "*"))

    @property
    def eos_id(self):
        return self.get_pos_id(("EOS", "*", "*", "*"))

    def get_pos_id(self, inputs: tuple) -> int:
        return self._pos_ids.index(inputs[0] + "." + inputs[1] + "." + inputs[2] + "." + inputs[3])


class AnyaDictionary:
    def __init__(self, dict_path="AnyaLM", fasttext_model_path="anya-ft.bin", model: Optional[AnyaLM]=None, device="cpu"):
        self._dict_path = dict_path
        self._pos_id = AnyaDicPosId()
        self._logger = getLogger("AnyaDictionary")

        ft_file_path = os.path.join(self._dict_path, fasttext_model_path)
        self._ft_model = fasttext.load_model(ft_file_path)

        self._model = model
        self._device = device
        if self._model is not None:
            self._model.to(self._device)

        anya_words = AnyaWords()
        dict_file_path = os.path.join(self._dict_path, "anya_dict.pb")
        with open(dict_file_path, "rb") as f:
            data = f.read()
            anya_words.ParseFromString(data)

        trie_key = []
        trie_val = []
        self._words = []
        for i, word in enumerate(anya_words.words):
            trie_key.append(word.read)
            trie_val.append((i,))
            self._words.append(word)
        self._trie = marisa_trie.RecordTrie("<L", zip(trie_key, trie_val))

    @property
    def pos_id_size(self):
        return self._pos_id.pos_id_size

    def embed(self, words: list):
        wt = []
        for wid in words:
            if wid == -1:
                # BOS = -1
                w_emb = torch.from_numpy(self._ft_model["__BOS"])
                p_emb = self._model.pos_emb(torch.tensor(self._pos_id.bos_id))
            else:
                w_emb = torch.from_numpy(self._ft_model[self.surface(wid)])
                p_emb = self._model.pos_emb(torch.tensor(self.pos(wid)))
            wt.append(torch.cat([w_emb, p_emb], dim=0).unsqueeze(0))
        return torch.cat(wt).unsqueeze(0).to(self._device)

    def predict(self, words: list):
        wt = self.embed(words)
        y = self._model(inputs_embeds=wt)
        return y.logits

    def build_word_tree(self, in_text):
        word_set = [[] for _ in range(len(in_text))]
        for i in range(len(in_text)):
            for prefix in self._trie.prefixes(in_text[i:]):
                word_set[i].append(prefix)
        return word_set

    def gets(self, ym):
        return list(set([wid[0] for wid in self._trie[ym]]))

    def loss(self, y, y_hat):
        return self._model.loss_func(y, y_hat)

    def surface(self, wid):
        return self._words[wid].surface

    def pos(self, wid):
        return self._words[wid].pos
