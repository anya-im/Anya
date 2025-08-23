import os
import marisa_trie
from logging import getLogger
from .pb import AnyaWords


class AnyaDictionary:
    def __init__(self, dict_path: str):
        self._dict_path = dict_path
        self._logger = getLogger("AnyaDictionary")
        dict_file_path = os.path.join(self._dict_path, "anya_dict.pb")

        anya_words = AnyaWords()
        with open(dict_file_path, "rb") as f:
            data = f.read()
            anya_words.ParseFromString(data)

        trie_key = []
        trie_val = []
        for i, word in enumerate(anya_words.words):
            trie_key.append(word.read)
            trie_val.append(word.surface.encode(encoding="utf-8"))
        self._trie = marisa_trie.BytesTrie(zip(trie_key, trie_val))

    def build_word_tree(self, in_text: str):
        word_set = [[] for _ in range(len(in_text))]
        for i in range(len(in_text)):
            for prefix in self._trie.prefixes(in_text[i:]):
                word_set[i].append(prefix)
        return word_set

    def gets(self, ym):
        return list(set([surface.decode(encoding="utf-8") for surface in self._trie[ym]]))
