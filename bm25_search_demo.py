#!/usr/bin/env python
# -*- coding: utf-8 -*-
import jieba
from rank_bm25 import BM25L
from typing import List
from base import logger


class BM25SearchDemo:
    def __init__(self, documents: List[str]):

        self.documents = documents

        self.tokenized_docs = [jieba.lcut(doc) for doc in documents]  # List[List[str]]

        self.bm25 = BM25L(self.tokenized_docs)
        logger.info(f"BM25modelinitializationcompletefilesafterwordsplit: {self.tokenized_docs}")

    def search(self, query):

        tokenized_query = jieba.lcut(query)  # List[str]
        try:

            scores = self.bm25.get_scores(tokenized_query)
            print(f'scores--{scores}')

            best_idx = scores.argmax()
            best_score = scores[best_idx]
            best_doc = self.documents[best_idx]
            logger.info(f"Search: {query}, BestMatch: {best_doc}, Score: {best_score}")
            return best_doc, best_score
        except Exception as e:
            logger.error(f"SearchFailed: {e}")
            return None, 0.0


def main():

    documents = ["How toConfigureNginx", "Nginx Nginx Wrong-doing."]

    bm25_search = BM25SearchDemo(documents)

    query = "NginxConfigure"

    result, score = bm25_search.search(query)
    if result:
        logger.info(f"QueryResults: {result}, Score: {score}")
    else:
        logger.info("Nomatchingresultsfound")


if __name__ == "__main__":
    main()