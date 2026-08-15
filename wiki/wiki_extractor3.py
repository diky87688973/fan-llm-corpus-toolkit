import html
import xml.etree.ElementTree as ET
import re
import logging
import os
import time
import argparse
from tqdm import tqdm
from typing import Dict, List, Optional

# ========== 预编译正则（模块级，只编译一次，加速重复调用） ==========
_RE_EMPTY_PAREN = re.compile(r"（\s*）")
_RE_EMPTY_PAREN_COMMA = re.compile(r"（，*）")
_RE_DIGIT_SPACE_5 = re.compile(r"[\d\s]{5,}")
_RE_ELLIPSIS = re.compile(r"…+")
_RE_EMPTY_QUOTE = re.compile(r"\u201c\u201d")  # ""
_RE_EMPTY_BOOK = re.compile(r"《\s*》")
_RE_DOU_COMMA = re.compile(r"。，")
_RE_COMMA_DOU = re.compile(r"，。")
_RE_MULTI_DOU = re.compile(r"。+")
_RE_MULTI_COMMA = re.compile(r"，+")
_RE_LEAD_PUNCT = re.compile(r"^[\s、。，？！；：]+")
_RE_ZIP_US = re.compile(r"^\d+美国邮区编号邮区编号地名信息系统")
_RE_ZIP_PHONE = re.compile(r"^美国邮区编号\s?电话区号地名信息系统")
_RE_ZIP_GIS = re.compile(r"^美国邮区编号\s?地名信息系统")
_RE_WORD_REPEAT_SP = re.compile(r'([^ \n]+)\s+\1')
_RE_WORD_REPEAT = re.compile(r'([^ \n]{2,})\s*\1')
_RE_EMPTY_BOOK2 = re.compile(r"《[\s,，;；。]*》")
_RE_EMPTY_QUOTE2 = re.compile(r"\u201c[\s,，;；。]*\u201d")  # “...”
_RE_PUNCT_RPAREN = re.compile(r"[,，;；。]+）")
_RE_LEAD_DIGIT_SP = re.compile(r"^\d+\s")
_RE_WHITESPACE = re.compile(r"\s+")
_RE_PUNCT_NORM = re.compile(r" *([,，;；。、:：!！?？])+ *")
_RE_REF_TAIL = re.compile(r"[。，\s]参考文献\s*$")

_RE_GALLERY = re.compile(r"<gallery[^>]*>[\s\S]*?</gallery>", re.DOTALL)
_RE_KUOHAO2 = re.compile(r'\{\|(?:\{[^\|]|[^{])+?\|\}', re.DOTALL)
_RE_WIKI_NS = re.compile(r"\[\[(?:File|Category|Wikipedia|User|Talk|Help|Template|MediaWiki|Module|Portal|模板|模版|分类|文件|讨论|帮助|模块|专题)", re.DOTALL)
_RE_LINK_CONTENT = re.compile(r"\[\[([^\[\]]*?)\]\]", re.DOTALL)
_RE_CN_PAREN = re.compile(r"（.*?）", re.DOTALL)
_RE_DOUBLE_BRACE = re.compile(r'{{.*?}}', re.DOTALL)
_RE_WIKI_FLG = re.compile(r"--\u200B--WIKI--FLG--\u200B--.*?\]\]", re.DOTALL)
_RE_HTML_COMMENT = re.compile(r'<!--.*?-->', re.DOTALL)
_RE_REF_TAG = re.compile(r'<ref[^>]*>.*?</ref>', re.DOTALL)
_RE_EXT_LINK_KEEP = re.compile(r'\[https?://[^\s\]]+\s+([^\]]+)\]')
_RE_EXT_LINK_DROP = re.compile(r'\[https?://[^\]]+\]')
_RE_TABLE = re.compile(r'\{\|.*?\|\}', re.DOTALL)
_RE_HTML_TAG = re.compile(r'<[^>]+>')
_RE_BOLD_ITALIC = re.compile(r"''+")
_RE_MAGIC_WORD = re.compile(r'__[A-Z_]+__')
_RE_HEADER = re.compile(r'={2,6}\s*(.*?)\s*={2,6}')
_RE_NEWLINE = re.compile(r'\n+')
_RE_SPACES = re.compile(r' +')
_RE_TEMPLATE_NAME = re.compile(r'\{\{\s*([^|{}]*)')
_RE_LIST_ITEM = re.compile(r'^\*+\s')
_RE_NUM_LIST = re.compile(r'^#+\s')
_RE_REDIRECT_QUALITY = re.compile(r'^#(redirect|重定向)', re.IGNORECASE)
_RE_CHINESE_CHARS = re.compile(r'[\u4e00-\u9fff]')


class WikiTextCleaner:
    """专门处理维基百科文本格式的清理器"""

    def __init__(self):
        # 只保留中文与常见标点的字符集（用于 cleanup_all_not_chinese_simple）
        _keep_chars = (
            r"[\u4e00-\u9fff0-9"
            r"\u3000\u3001\u3002\uff0c\u3002\uff1f\uff01\uff1b\uff1a"
            r"\u201c\u201d\u2018\u2019\uff08\uff09\u300a\u300b"
            r"\u2014\u2026\uff5e\u3010\u3011]"
        )
        self._re_not_keep_chars = re.compile(f"[^{_keep_chars[1:-1]}]")
        # 需要保留的内部链接命名空间（这些可能是内容的一部分）
        self.content_namespaces = {
            '': True,  # 主命名空间
            'Template': False,
            'Category': False,
            'File': False,
            'Image': False,
            'Wikipedia': False,
            'Help': False,
            'Portal': False,
            'Module': False
        }

        # 需要移除的模板
        self.remove_templates = {
            'refimprove', 'noteTA', 'redirect', 'otheruse', 'main', 'see also',
            'cite web', 'cite book', 'cite journal', 'citation needed',
            'more footnotes needed', 'redirect2', 'hatnote group', 'guideline',
            'nutshell', 'rules', 'portal', 'economics sidebar', 'other uses',
            'distinguish', 'expert needed', 'refbegin', 'refend', 'unreferenced',
            'expand language', 'hatnote', 'quotebox', 'timeline', 'infobox'
        }

    def clean_wiki_text(self, text: str) -> str:
        """
        清理维基百科文本，提取纯净内容
        """
        if not text:
            return ""

        # # 处理步骤按照依赖关系和复杂度排序
        text = self.remove_html_tag_with_unescape(text)
        text = self.remove_comments(text)
        text = self.remove_ref_tags(text)
        text = self.remove_kuohao1(text)
        # text = self.remove_prefix_empty(text)
        text = self.remove_kuohao2(text)
        # text = self.remove_file_tag(text)
        # text = self.remove_templates_completely(text)
        # text = self.process_internal_links(text)
        text = self.remove_external_links(text)
        text = self.remove_tables(text)
        text = self.remove_html_tags(text)
        text = self.remove_formatting(text)
        text = self.remove_section_headers(text)
        text = self.cleanup_whitespace(text)

        text = self.cleanup_all_not_chinese_simple(text)
        text = self.cleanup_all_not_chinese(text)

        return text

    # 直接去掉所有非中文字符集
    def cleanup_all_not_chinese(self, text: str) -> str:
        text = _RE_EMPTY_PAREN.sub('', text)
        text = _RE_EMPTY_PAREN_COMMA.sub('', text)
        text = _RE_DIGIT_SPACE_5.sub('', text)
        text = _RE_ELLIPSIS.sub('…', text)
        text = _RE_EMPTY_QUOTE.sub('', text)
        text = _RE_EMPTY_BOOK.sub('', text)
        text = _RE_DOU_COMMA.sub('。', text)
        text = _RE_COMMA_DOU.sub('。', text)
        text = _RE_MULTI_DOU.sub('。', text)
        text = _RE_MULTI_COMMA.sub('，', text)
        text = _RE_LEAD_PUNCT.sub('', text)
        text = _RE_ZIP_US.sub('', text)
        text = _RE_ZIP_PHONE.sub('', text)
        text = _RE_ZIP_GIS.sub('', text)
        text = _RE_WORD_REPEAT_SP.sub(r'\1', text)
        text = _RE_WORD_REPEAT.sub(r'\1', text)
        text = _RE_EMPTY_BOOK2.sub('', text)
        text = _RE_EMPTY_QUOTE2.sub('', text)
        text = _RE_PUNCT_RPAREN.sub('', text)
        text = _RE_LEAD_DIGIT_SP.sub('', text)
        text = _RE_WHITESPACE.sub(' ', text)
        text = _RE_PUNCT_NORM.sub(r'\1', text)
        text = _RE_REF_TAIL.sub(r'。', text)

        return text.strip()

    def cleanup_all_not_chinese_simple(self, text: str) -> str:
        """
        简单实用的版本：只保留中文汉字和常见中文标点
        """
        text = self._re_not_keep_chars.sub(' ', text)
        text = _RE_WHITESPACE.sub(' ', text)
        return text.strip()

    # def remove_prefix_empty(self, text: str) -> str:
    #     text = re.sub(r"\n[:;*]\s*", '\n', text, flags=re.DOTALL)
    #     return text

    def remove_html_tag_with_unescape(self, text: str) -> str:
        original_html = html.unescape(text)
        return _RE_GALLERY.sub('', original_html)

    def remove_kuohao2(self, text: str) -> str:
        """递归移除 {| *** {| *** |} *** |}"""
        new_text = text
        while True:
            old_text = new_text
            new_text = _RE_KUOHAO2.sub('', old_text)
            if len(old_text) == len(new_text):
                break
        return new_text

    def remove_kuohao1(self, text: str) -> str:
        """移除 [[File:Wundt-research-group.jpg|thumb|right|[[威廉·冯特]] (坐)与他的同事在第一个心理实验室里。冯特被誉为第一个将心理学作为科学独立于哲学、生物学来研究的人]] """
        new_text = text
        # new_text = re.sub(r'\[\[(?:File|Category|Wikipedia|User|Talk|Help|Template|MediaWiki|Module|Portal|模板|分类|文件|讨论|帮助|模块|专题):(?:(?:\[\[[^\]]+\]\])|[^\]])+\]\]', '', text, flags=re.DOTALL)
        # pattern = r'\[\[(?:File|Category|Wikipedia|User|Talk|Help|Template|MediaWiki|Module|Portal|模板|分类|文件|讨论|帮助|模块|专题)+.*?\]\]'
        # new_text = re.sub(pattern,'', text, flags=re.DOTALL)

        new_text = _RE_WIKI_NS.sub("--\u200B--WIKI--FLG--\u200B--", new_text)
        # while True:
        #     new_text = re.sub(r"<<<<<<<<<<<<<<<<__WIKI__FLG__>>>>>>>>>>>>>>>>.*?\]\]", '', new_text, flags=re.DOTALL)
        #     if new_text == text:
        #         break
        #     text = new_text

        while True:
            new_text = _RE_LINK_CONTENT.sub(r"\1", new_text)
            # 注意：全角括号（.*?）会删掉所有括号内内容，包括有效说明如「北京（中国首都）」→「北京」
            new_text = _RE_CN_PAREN.sub('', new_text)
            new_text = _RE_DOUBLE_BRACE.sub('', new_text)
            if new_text == text:
                break
            text = new_text

        text = _RE_WIKI_FLG.sub('', text)
        return text

    # def remove_empty_kuohao(self, text: str) -> str:
    #     """移除
    #         （{{langx|en|Sociology}}）
    #         （{{bd|403年||444年|2月26日|}}）
    #         （{{langx|ru|Владимир|Vladimir}}；{{langx|orv| Володимѣрь}}）
    #     """
    #     # text = re.sub(r"（\{\{(?:langx?|Langx?|bd|Circa|Infobox|Starbox|广播电台|藝人|NoteTag|notetag|infobox|nowrap|Album|VG|Video|Cquote|Ethnic|Plainlist|Weather|plainlist|Image|Automatic|Airport|cquote|refn|chembox|nihongo|efn|drugbox|v_)[\s\S]*?\}\}）", '', text, flags=re.DOTALL)
    #     # text = re.sub(r"（\{\{[\s\S]*?\}\}）",'', text, flags=re.DOTALL)
    #     # text = re.sub(r"（，*）", '', text, flags=re.DOTALL)
    #     # text = re.sub(r"（(?:[^）]+：)*?）", '', text, flags=re.DOTALL)
    #     while True:
    #         # 查找最内层的模板（不包含嵌套模板的模板）
    #         new_text = re.sub(r"（[\s\S]*?）", '', text, flags=re.DOTALL)
    #         if new_text == text:
    #             break
    #         text = new_text
    #     return text

    def remove_comments(self, text: str) -> str:
        """移除HTML注释"""
        return _RE_HTML_COMMENT.sub('', text)

    def remove_ref_tags(self, text: str) -> str:
        """移除引用标签"""
        return _RE_REF_TAG.sub('', text)

    # def remove_templates_completely(self, text: str) -> str:
    #     """完全移除所有模板（包括嵌套模板）"""
    #     # 使用迭代方法移除嵌套模板，不使用递归语法
    #     # 持续移除模板，直到没有更多模板
    #     while True:
    #         # 查找最内层的模板（不包含嵌套模板的模板）
    #         new_text = re.sub(
    #             # r'\{\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\}',
    #             r'\{\{[\s\S]*?\}\}',
    #             '',
    #             # self._process_template,
    #             text,
    #             flags=re.DOTALL
    #         )
    #         if new_text == text:
    #             break
    #         text = new_text
    #     return text

    def _process_template(self, match) -> str:
        """处理单个模板"""
        template_content = match.group(0)
        template_name = self._get_template_name(template_content)

        # 移除特定的模板
        if template_name and template_name.lower() in self.remove_templates:
            return ""

        # 对于信息框等模板，可以尝试提取关键信息
        if template_name and template_name.lower() in {'infobox', 'taxobox'}:
            return self._extract_infobox_content(template_content)

        # 默认移除所有其他模板
        return ""

    def _get_template_name(self, template_content: str) -> str:
        """提取模板名称"""
        match = _RE_TEMPLATE_NAME.search(template_content)
        return match.group(1).strip() if match else ""

    def _extract_infobox_content(self, template_content: str) -> str:
        """从信息框模板中提取内容（简化版）"""
        # 这里可以扩展以提取特定字段
        return ""

    # def process_internal_links(self, text: str) -> str:
    #     """处理内部链接，提取显示文本"""
    #
    #     def process_link(match):
    #         link_content = match.group(1)
    #
    #         # 检查命名空间
    #         namespace_match = re.match(r'([^:]+):(.*)', link_content)
    #         if namespace_match:
    #             namespace = namespace_match.group(1).strip()
    #             if namespace not in self.content_namespaces:
    #                 return ""  # 移除非内容命名空间的链接
    #
    #         # 处理管道符号（显示文本）
    #         if '|' in link_content:
    #             parts = link_content.split('|')
    #             return parts[-1]  # 返回显示文本
    #         else:
    #             return link_content  # 返回链接文本
    #
    #     return re.sub(r'\[\[([^\]]+?)\]\]', process_link, text)

    def remove_external_links(self, text: str) -> str:
        """处理外部链接"""
        # 保留有描述文本的外部链接
        text = _RE_EXT_LINK_KEEP.sub(r'\1', text)
        # 移除没有描述文本的外部链接
        text = _RE_EXT_LINK_DROP.sub('', text)
        return text

    def remove_tables(self, text: str) -> str:
        """移除表格（维基语法 {| ... |}）"""
        return _RE_TABLE.sub('', text)

    def remove_html_tags(self, text: str) -> str:
        """移除HTML标签"""
        return _RE_HTML_TAG.sub('', text)

    def remove_formatting(self, text: str) -> str:
        """移除格式化标记"""
        # 移除粗体、斜体
        text = _RE_BOLD_ITALIC.sub('', text)
        # 移除其他维基格式
        text = _RE_MAGIC_WORD.sub('', text)
        return text

    def remove_section_headers(self, text: str) -> str:
        """处理章节标题"""
        # 移除章节标记但保留标题文本
        text = _RE_HEADER.sub(r'\1', text)
        return text

    def cleanup_whitespace(self, text: str) -> str:
        """清理空白字符"""
        text = _RE_NEWLINE.sub('\\n', text)
        text = _RE_SPACES.sub(' ', text)
        text = text.strip()
        return text

    def extract_plain_text(self, wiki_text: str) -> str:
        """
        主入口点：从维基文本提取纯净文本
        """
        # wiki_text = wiki_text.strip()
        wiki_text = self.clean_wiki_text(wiki_text)
        # wiki_text = re.sub(r'\n+', '\n', wiki_text)
        wiki_text = '\\n'.join(wiki_text.split('\n'))
        return wiki_text.strip().strip('\\n').strip('，').strip('\\n').strip('，')

    # def extract_plain_text_bak(self, wiki_text: str) -> str:
    #     """
    #     主入口点：从维基文本提取纯净文本
    #     """
    #     # 首先分离出可能包含重要信息的部分
    #     lines = wiki_text.split('\n')
    #     cleaned_lines = []
    #
    #     for line in lines:
    #         # 跳过明显的元数据行
    #         if self._is_metadata_line(line):
    #             continue
    #
    #         # 清理每一行
    #         cleaned_line = self.clean_wiki_text(line)
    #         if cleaned_line.strip():
    #             cleaned_lines.append(cleaned_line)
    #
    #     return '\n'.join(cleaned_lines)

    def _is_metadata_line(self, line: str) -> bool:
        """判断是否为元数据行"""
        line = line.strip()
        return (
                line.startswith('{{') or
                line.startswith('|') or  # 表格行
                line.startswith('!') or  # 表格标题行
                _RE_LIST_ITEM.match(line) or  # 列表项
                _RE_NUM_LIST.match(line) or  # 编号列表
                len(line) < 3  # 过短的行
        )


class WikiExtractor:
    """维基百科数据提取器类"""

    def __init__(self, input_file, output_dir, max_pages=-1, verbose=False):
        """
        初始化提取器

        Args:
            input_file: 输入XML文件路径
            output_dir: 输出目录路径
            max_pages: 最大处理页数，-1表示无限制
            verbose: 是否显示详细日志
        """
        self.input_file = input_file
        self.output_dir = output_dir
        self.max_pages = max_pages
        self.verbose = verbose

        # 设置输出文件路径
        self.output_file = os.path.join(output_dir, "wiki_corpus.txt")
        self.debug_output_file = os.path.join(output_dir, "debug_output.txt")
        self.log_file = os.path.join(output_dir, "wiki_processing.log")

        os.makedirs(output_dir, exist_ok=True)

        # 初始化日志
        self.setup_logging()

        # 从WikiExtractor借鉴的丢弃元素列表
        self.discardElements = [
            'gallery', 'timeline', 'noinclude', 'pre', 'table', 'tr', 'td', 'th',
            'caption', 'div', 'form', 'input', 'select', 'option', 'textarea',
            'ul', 'li', 'ol', 'dl', 'dt', 'dd', 'menu', 'dir', 'ref', 'references',
            'img', 'imagemap', 'source', 'small'
        ]

        # 非文章页面的命名空间前缀
        self.non_article_namespaces = [
            'Wikipedia:', 'User:', 'Talk:', '讨论:', '帮助:', 'Help:',
            'Template:', '模板:', 'Category:', '分类:', 'File:', '文件:',
            'MediaWiki:', 'Module:', '模块:', 'Portal:', '专题:'
        ]

        # 初始化维基文本清理器
        self.wiki_cleaner = WikiTextCleaner()

    def setup_logging(self):
        """设置日志配置"""
        # 创建日志记录器
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)

        # 清除现有的处理器
        logger.handlers.clear()

        # 文件处理器（记录所有级别的日志）
        file_handler = logging.FileHandler(self.log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        # 控制台处理器（根据verbose参数设置级别）
        console_handler = logging.StreamHandler()
        console_level = logging.INFO if self.verbose else logging.WARNING
        console_handler.setLevel(console_level)
        console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

    def is_non_article_page(self, title, ns):
        """判断是否是非文章页面"""
        # 检查命名空间
        if ns != "0":  # 0是主命名空间（文章）
            return True, f"非主命名空间 (ns: {ns})"

        # 检查标题前缀
        for prefix in self.non_article_namespaces:
            if title.startswith(prefix):
                return True, f"非文章页面标题: {prefix}"

        return False, "是文章页面"

    def dropNested(self, text, openDelim, closeDelim):
        """移除嵌套结构"""
        openRE = re.compile(openDelim, re.IGNORECASE)
        closeRE = re.compile(closeDelim, re.IGNORECASE)

        spans = []
        nest = 0
        start = openRE.search(text, 0)
        if not start:
            return text

        end = closeRE.search(text, start.end())
        next = start

        while end:
            next = openRE.search(text, next.end())
            if not next:
                while nest:
                    nest -= 1
                    end0 = closeRE.search(text, end.end())
                    if end0:
                        end = end0
                    else:
                        break
                spans.append((start.start(), end.end()))
                break

            while end.end() < next.start():
                if nest:
                    nest -= 1
                    last = end.end()
                    end = closeRE.search(text, end.end())
                    if not end:
                        if spans:
                            span = (spans[0][0], last)
                        else:
                            span = (start.start(), last)
                        spans = [span]
                        break
                else:
                    spans.append((start.start(), end.end()))
                    start = next
                    end = closeRE.search(text, next.end())
                    break

            if next != start:
                nest += 1

        return self.dropSpans(spans, text)

    def dropSpans(self, spans, text):
        """移除指定范围的文本"""
        spans.sort()
        res = ''
        offset = 0
        for s, e in spans:
            if offset <= s:
                if offset < s:
                    res += text[offset:s]
                offset = e
        res += text[offset:]
        return res

    def clean_text(self, text):
        """清理文本内容"""
        if not text:
            return ""

        # 使用专业的维基文本清理器
        return self.wiki_cleaner.extract_plain_text(text)

    def estimate_total_pages(self):
        """估算总页数"""
        logging.info("正在估算总页数...")
        page_count = 0
        file_size = os.path.getsize(self.input_file)

        with tqdm(total=file_size, desc="估算页面数", unit='B', unit_scale=True) as pbar:
            with open(self.input_file, 'rb') as f:
                for line in f:
                    if b'<page>' in line:
                        page_count += 1
                    pbar.update(len(line))

        logging.info(f"估计总页数: {page_count}")
        return page_count

    def is_quality_text(self, text, title):
        """质量检查函数"""
        if not text:
            return False, "空文本"

        # 跳过重定向
        if _RE_REDIRECT_QUALITY.match(text):
            return False, "重定向页面"

        # 检查长度
        if len(text) < 100:
            return False, f"文本过短({len(text)}字符)"

        # 检查中文比例
        chinese_chars = _RE_CHINESE_CHARS.findall(text)
        chinese_ratio = len(chinese_chars) / len(text) if text else 0

        if chinese_ratio < 0.1:
            return False, f"中文比例过低({chinese_ratio:.2%})"

        return True, "质量合格"

    def extract(self):
        """执行提取过程"""
        os.makedirs(self.output_dir, exist_ok=True)
        total_pages = self.estimate_total_pages()
        max_pages = total_pages if self.max_pages == -1 else min(self.max_pages, total_pages)

        start_time = time.time()
        page_count = 0
        success_count = 0

        with tqdm(total=max_pages, desc="处理页面", unit="page") as pbar:
            context = ET.iterparse(self.input_file, events=("start", "end"))
            context = iter(context)
            event, root = next(context)

            with open(self.output_file, 'w', encoding='utf-8') as out_file, \
                    open(self.debug_output_file, 'w', encoding='utf-8') as debug_file:

                for event, elem in context:
                    if event == "end" and elem.tag.endswith("page"):
                        if page_count >= max_pages:
                            break

                        try:
                            # 获取命名空间
                            if elem.tag.startswith('{'):
                                namespace = elem.tag.split('}')[0] + '}'
                            else:
                                namespace = "{http://www.mediawiki.org/xml/export-0.11/}"

                            # 提取页面信息
                            title_elem = elem.find(f".//{namespace}title")
                            ns_elem = elem.find(f".//{namespace}ns")
                            revision_elem = elem.find(f".//{namespace}revision")
                            text_elem = revision_elem.find(f".//{namespace}text") if revision_elem is not None else None

                            title = title_elem.text if title_elem is not None else "无标题"
                            ns = ns_elem.text if ns_elem is not None else "0"
                            raw_text = text_elem.text if text_elem is not None and text_elem.text else ""

                            logging.info(f"处理页面 {page_count}: {title} (ns: {ns})")

                            # 检查是否是非文章页面
                            is_non_article, reason = self.is_non_article_page(title, ns)
                            if is_non_article:
                                logging.info(f"✗ 跳过页面: {title} - 原因: {reason}")
                                debug_file.write(f"=== 页面 {page_count}: {title} ===\n")
                                debug_file.write(f"跳过原因: {reason}\n")
                                debug_file.write("=" * 80 + "\n\n")
                                page_count += 1
                                pbar.update(1)
                                continue

                            if raw_text:
                                clean_text_content = self.clean_text(raw_text)
                                is_quality, quality_reason = self.is_quality_text(clean_text_content, title)

                                if is_quality:
                                    out_file.write(f"{clean_text_content}\n")
                                    success_count += 1
                                    logging.info(f"✓ 保留页面: {title}")
                                else:
                                    logging.info(f"✗ 跳过页面: {title} - 原因: {quality_reason}")

                                # 写入调试文件
                                debug_file.write(f"=== 页面 {page_count}: {title} ===\n")
                                debug_file.write(f"原始文本片段: {raw_text}...\n")
                                debug_file.write(f"清理后文本: {clean_text_content}...\n")
                                # debug_file.write(f"原始文本片段: {raw_text[:500]}...\n")
                                # debug_file.write(f"清理后文本: {clean_text_content[:500]}...\n")
                                debug_file.write(f"质量检查: {'通过' if is_quality else '不通过'} - {quality_reason}\n")
                                debug_file.write("=" * 80 + "\n\n")
                            else:
                                logging.info(f"✗ 跳过页面: {title} - 原因: 无文本内容")
                                debug_file.write(f"=== 页面 {page_count}: {title} ===\n")
                                debug_file.write("无文本内容\n")
                                debug_file.write("=" * 80 + "\n\n")

                            page_count += 1
                            pbar.update(1)

                            # 更新进度条
                            elapsed = time.time() - start_time
                            postfix_info = {
                                '成功率': f'{success_count / page_count * 100:.1f}%' if page_count > 0 else '0%'
                            }
                            if self.verbose:
                                postfix_info['速度'] = f'{page_count / elapsed:.1f}页/秒'
                            pbar.set_postfix(postfix_info)

                        except Exception as e:
                            logging.error(f"处理页面 {page_count} 时出错: {e}")
                            debug_file.write(f"=== 页面 {page_count}: 处理错误 ===\n")
                            debug_file.write(f"错误信息: {e}\n")
                            debug_file.write("=" * 80 + "\n\n")
                            page_count += 1
                            pbar.update(1)

                        finally:
                            root.clear()

        # 输出统计信息
        end_time = time.time()
        total_time = end_time - start_time
        logging.info(f"处理完成! 总页数: {page_count}, 成功提取: {success_count}")
        logging.info(f"总耗时: {total_time:.2f}秒")
        logging.info(f"平均速度: {page_count / total_time:.2f}页/秒")

        return {
            "total_pages": page_count,
            "success_count": success_count,
            "success_rate": success_count / page_count if page_count > 0 else 0,
            "time_taken": total_time
        }


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='处理维基百科XML数据转储文件')
    parser.add_argument('-i', '--input', required=True, help='输入XML文件路径')
    parser.add_argument('-o', '--output', required=True, help='输出目录路径')
    parser.add_argument('-m', '--max-pages', type=int, default=-1,
                        help='最大处理页数，-1表示无限制')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='详细模式，在控制台显示更多信息')

    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"错误：输入文件 '{args.input}' 不存在")
        return

    extractor = WikiExtractor(args.input, args.output, args.max_pages, args.verbose)
    result = extractor.extract()

    print(f"处理完成！成功提取 {result['success_count']}/{result['total_pages']} 页")
    print(f"成功率: {result['success_rate']:.2%}")


if __name__ == "__main__":
    main()


# ============================
# 新增的 EnhancedWikiCleaner 类
# 替换原有的清洗逻辑
# ============================

class EnhancedWikiCleaner:
    """增强版维基百科文本清理器"""

    def __init__(self, min_length=50, language='zh'):
        self.min_length = min_length
        self.language = language

        # 预编译所有正则表达式
        self._compile_patterns()

    def _compile_patterns(self):
        """编译所有正则表达式模式"""
        # 基础模式
        self.redirect_pattern = re.compile(r'^#(?:重定向|REDIRECT|redirect)\s*\[\[.*\]\]', re.IGNORECASE | re.MULTILINE)

        # HTML相关
        self.html_comment_pattern = re.compile(r'<!--.*?-->', re.DOTALL)
        self.html_tag_pattern = re.compile(r'<[^>]+>')

        # 引用
        self.ref_pattern = re.compile(r'<ref[^>]*?>.*?</ref>', re.DOTALL | re.IGNORECASE)
        self.ref_simple_pattern = re.compile(r'<ref[^>]*?/>', re.IGNORECASE)

        # 模板（处理嵌套）
        self.template_pattern = re.compile(r'\{\{(?:[^{}]|\{\{[^{}]*?\}\})*?\}\}', re.DOTALL)

        # 链接
        self.internal_link_pattern = re.compile(r'\[\[([^|\]]+)(?:\|([^\]]+))?\]\]')
        self.external_link_pattern = re.compile(r'\[https?://[^\]]+\]')

        # 特殊标记
        self.file_image_pattern = re.compile(r'\[\[(?:File|Image|檔案|文件):[^]]+\]\]', re.IGNORECASE)
        self.category_pattern = re.compile(r'\[\[Category:[^]]+\]\]', re.IGNORECASE)

        # 格式化
        self.bold_italic_pattern = re.compile(r"''+")
        self.header_pattern = re.compile(r'^={2,}\s*(.*?)\s*={2,}$', re.MULTILINE)

        # 表格
        self.table_pattern = re.compile(r'\{\|[^}]*?\|\}', re.DOTALL)

        # 清理空白
        self.multiple_spaces_pattern = re.compile(r'\s+')
        self.multiple_newlines_pattern = re.compile(r'\n\s*\n\s*\n+')
        # 参考文献等章节（一步匹配所有）
        ref_section_names = '参考文献|参考资料|参考书目|参考来源|外部链接|相关链接|参见|參考'
        self.ref_section_pattern = re.compile(
            rf'(==+\s*(?:{ref_section_names})\s*==+.*?)(?=(==+\s*[^=]|$))',
            re.DOTALL | re.IGNORECASE
        )
        self.magic_word_pattern = re.compile(r'__[A-Z]+__')
        self.url_pattern = re.compile(r'https?://\S+')
        self.list_marker_pattern = re.compile(r'^[\*#:;]+', re.MULTILINE)

    def clean_wiki_text(self, text: str) -> str:
        """清洗维基百科文本 - 只清理标签，不截断内容"""
        if not text:
            return ""

        try:
            # 1. 检查重定向
            if self.redirect_pattern.match(text.strip()):
                return ""

            # 2. 解码HTML实体
            text = html.unescape(text)

            # 3. 移除HTML注释
            text = self.html_comment_pattern.sub('', text)

            # 4. 移除所有引用标记
            text = self.ref_pattern.sub('', text)
            text = self.ref_simple_pattern.sub('', text)

            # 5. 递归移除嵌套模板（最多5层）
            for _ in range(10):
                old_text = text
                text = self.template_pattern.sub('', text)
                if text == old_text:
                    break

            # 6. 移除参考文献章节
            text = self.ref_section_pattern.sub('', text)

            # 7. 移除表格
            text = self.table_pattern.sub('', text)

            # 8. 移除文件、图片标记
            text = self.file_image_pattern.sub('', text)

            # 9. 移除分类标记
            text = self.category_pattern.sub('', text)

            # 10. 处理内部链接
            def replace_link(match):
                link = match.group(1)
                display = match.group(2)
                return display if display else link

            text = self.internal_link_pattern.sub(replace_link, text)

            # 11. 移除外部链接
            text = self.external_link_pattern.sub('', text)

            # 12. 移除HTML标签
            text = self.html_tag_pattern.sub('', text)

            # 13. 移除格式化标记
            text = self.bold_italic_pattern.sub('', text)

            # 14. 移除标题标记，保留标题文本
            text = self.header_pattern.sub(r'\1', text)

            # 15. 清理空白字符
            text = self.multiple_spaces_pattern.sub(' ', text)
            text = self.multiple_newlines_pattern.sub('\n\n', text)

            # 16. 标准化标点
            text = text.replace('&lt;', '<').replace('&gt;', '>')
            text = text.replace('&amp;', '&').replace('&quot;', '"')
            text = text.replace('&apos;', "'").replace('&nbsp;', ' ')

            # 17. 移除维基魔术字
            text = self.magic_word_pattern.sub('', text)

            # 18. 移除URL
            text = self.url_pattern.sub('', text)

            # 19. 移除列表标记
            text = self.list_marker_pattern.sub('', text)

            return text.strip()

        except Exception as e:
            logging.debug(f"清洗文本时出错: {e}")
            return text  # 出错时返回原文本

    def extract_plain_text(self, wiki_text: str) -> str:
        """主入口点：从维基文本提取纯净文本"""
        wiki_text = self.clean_wiki_text(wiki_text)
        wiki_text = '\\n'.join(wiki_text.split('\n'))
        return wiki_text.strip().strip('\\n').strip('，')