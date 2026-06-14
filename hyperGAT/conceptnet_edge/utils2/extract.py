#此文件用来提取出文本中的关键短语。这两个类主要功能是通过不同的方式提取文本中的关键短语，其中 WordExtractor 使用了 KeywordExtractor，而 WordExtractorOld 使用了 Rake。
import random

import nltk
import RAKE
from rake_nltk import Rake
from nltk.stem import WordNetLemmatizer
from yake import KeywordExtractor

random.seed(123)
class WordExtractor(object):
    def __init__(self, ngram: int = 1, return_words: int = 7):
        nltk.download('wordnet')

        self._lemma = WordNetLemmatizer()
        self._initalized = False
        self.ngram = ngram
        self.return_words = return_words

    def _init(self):
        if not self._initalized:
            self._extractor = KeywordExtractor(
                n=self.ngram,
                top=self.return_words
            )
            self._initalized = True

    def __call__(self, text: str) -> list:
        return self._get_ranked_phrases(text)

    def _get_ranked_phrases(self, text: str) -> list:
        self._init()
        #KeywordExtractor类的extract_keywords函数，来自yake（Yet Another Keyword Extractor）
        #使用一种基于图的、无监督的算法来进行关键词提取，该算法考虑了单词之间的语义相关性和频率信息，从而得出最相关的关键词。extract_keywords 函数会对输入的文本进行处理，并返回提取出的关键词及其相关度分数，通常按照分数降序排列，以便用户可以选择排名靠前的关键词作为文本的代表性标签。
        keywords = self._extractor.extract_keywords(text)
        ret_keywords = []
        for keyword, score in keywords:
            #对提取出的关键词进行处理，分割或词性还原
            if len(keyword.split()) > 1:
                ret_keywords.append(keyword.lower())
            else:
                ret_keywords.append(self.lemmatize(keyword.lower()))
        return ret_keywords

    #词形还原
    def lemmatize(self, word: str) -> str:
        return self._lemma.lemmatize(word)

#这个类是用来抽取关键短语的，而非词
#关键词是： ['one inaccessible', 'told arbour bay', 'roof edge taken', 'several quotes', 'one less']
class WordExtractorOld(object):
    def __init__(self, use_smart_stop_list: bool = False):
        nltk.download('stopwords')
        nltk.download('wordnet')

        if use_smart_stop_list:
            self._extractor = Rake(set(RAKE.SmartStopList()))
        else:
            self._extractor = Rake()

        self._lemma = WordNetLemmatizer()

    def __call__(self, text: str, return_words: int = 5) -> list:
        phrases_with_score = self._get_ranked_phrases(text)
        phrases_with_score.sort(key=lambda x: x[0], reverse=True)
        phrases_with_score = phrases_with_score[:return_words]
        return [w for _, w in phrases_with_score]

    def _get_ranked_phrases(self, text: str) -> list:
        self._extractor.extract_keywords_from_text(text)
        return self._extractor.get_ranked_phrases_with_scores()

    def lemmatize(self, words: list) -> list:
        return [self._lemma.lemmatize(word) for word in words]