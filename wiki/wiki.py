import logging
import sys
from gensim.corpora import WikiCorpus
import zhconv
from nltk.tokenize import LineTokenizer
logging.basicConfig(format='%(asctime)s: %(levelname)s: %(message)s', level=logging.INFO)
'''
    extract data from wiki dumps(*articles.xml.bz2) by gensim.
    @2019-3-26
'''
def help():
    print("Usage: python wikipro.py zhwiki-20190320-pages-articles-multistream.xml.bz2 wiki.zh.txt")

bar=LineTokenizer(blanklines='keep')
def foo(x,minlen,maxlen,lower):
    return bar.tokenize(x)
if __name__ == '__main__':
    if len(sys.argv) < 3:
        help()
        sys.exit(1)
    logging.info("running %s" % ' '.join(sys.argv))
    inp, outp = sys.argv[1:3]
    i = 0
 
    output = open(outp, 'w',encoding='utf8')
    wiki = WikiCorpus(inp, dictionary={},tokenizer_func=foo,token_max_len=0xffffffff)
    for text in wiki.get_texts():
        output.write(zhconv.convert(" ".join(text),'zh-cn') + "\n")
        i = i + 1
        if (i % 10000 == 0):
            logging.info("Save "+str(i) + " articles")
    output.close()
    logging.info("Finished saved "+str(i) + "articles")
 
    # 命令行下运行
    # python wikipro.py zhwiki-20190320-pages-articles-multistream.xml.bz2 wiki.zh.txt
