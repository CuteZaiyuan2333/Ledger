"""判分。

norm/hit:宽判子串(强化训练奖励的基础):剥 markdown、NFKC、简繁、去变音符、标点清洗、英文数词→数字,
失败时走数值核心回退。
hit2:论文级判官——只判主张区(剔除引文块)+ 日期规范化 + 限定词剥离;返回 (1 命中 / 0 未中 / -1 坏题, 原因)。
reward2:强化训练奖励 = hit2 的主张区判定(0/1)。
改判据必须过本文件的回归样例:python -m pte.eval.judge
"""
from __future__ import annotations

import re
import unicodedata

try:
    from opencc import OpenCC
    _cc = OpenCC("t2s").convert
except Exception:                       # opencc 缺失时退化:繁简不折叠(宁可少判对,不误判)
    _cc = lambda x: x

_NUMW = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
         "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
         "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
         "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
         "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
         "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
         "ninety": "90", "hundred": "100", "thousand": "1000"}
_PUNCT = re.compile(r"[\s,，、。．\.\-–—_/()（）\[\]【】「」『』《》<>\"'“”‘’:：;；%％!！?？·•*`|]+")

# opencc 缺席时的繁简兜底(高频字;二期实测 個/裡 这类缺字造成整 shard 假阴性)
_T2S = str.maketrans("萬億兩零點剛國學個裡裏歲後過於與進場隊員勝賽車馬東華網幣圓鎊時歷"
                     "斯發計獲當選屆記錄稱號聯賽",
                     "万亿两零点刚国学个里里岁后过于与进场队员胜赛车马东华网币圆镑时历"
                     "斯发计获当选届记录称号联赛")
_RANGE = re.compile(r"(?<=\d)\s*(?:to|至|到|[-–—~～])\s*(?=\d)")
# 数字枚举连接(28、29日 / 6 和 8):去标点会把相邻数字粘成假数字串(2829),先统一成 ~。
# 逗号除外(英文 1,000 是千位分隔)。
_ENUM = re.compile(r"(?<=\d)\s*(?:、|和|及|與|与|或|and|or)\s*(?=\d)")
# 英文数词必须带词边界、且在去空格**之前**替换:去空格后 "transportation in erie"
# 含 "nine" ⟹ 被腐蚀成 …tatio9rie(实测假阴性)。长词优先,防 "eighteen" 先被 "eight" 咬掉。
_NUMW_RE = re.compile(r"\b(" + "|".join(sorted(_NUMW, key=len, reverse=True)) + r")\b")
_UNIT = [("厘米", "cm"), ("公分", "cm"), ("千米", "km"), ("公里", "km"), ("公斤", "kg")]

def norm(t: str) -> str:
    t = t.replace("**", "").replace("`", "")
    t = unicodedata.normalize("NFKD", _cc(t)).translate(_T2S)
    t = "".join(c for c in t if not unicodedata.combining(c))   # 去变音符 é→e
    t = t.lower()
    t = _RANGE.sub("~", t)              # 数字区间连接统一(1968 to 1972 / 1968–1972 → 1968~1972)
    t = _ENUM.sub("~", t)
    t = _NUMW_RE.sub(lambda m: _NUMW[m.group(1)], t)
    for z, u in _UNIT:
        t = t.replace(z, u)
    return _PUNCT.sub("", t)

# 数值核心回退:gold 常是带上下文的描述串("布里埃以南64公里"),回答措辞稍异
# ("距离布里埃(Briey)以南64公里")整串子串就断 —— 假阴性进 RL 奖励是头号毒源。
# 规则:每个「数字串+紧邻一个单位字」必须全部在场(保住 9个≠9场、1897≠1879 的区分),
# 且 gold 非数字部分若存在 ≥2 字块,至少一个 2-gram 在场(内容锚)。无数字的 gold 不回退。
_RUN = re.compile(r"\d+[a-z\u4e00-\u9fff]?")

def _core_hit(g: str, t: str) -> bool:
    runs = _RUN.findall(g)
    if not runs or not all(r in t for r in runs):
        return False
    if len(runs) >= 2:                  # ≥2 个数字串联合命中已足够特异,豁免内容锚
        return True
    chunks = [c for c in _RUN.sub("\x00", g).split("\x00") if len(c) >= 2]
    if not chunks:
        return True
    return any(c[i:i + 2] in t for c in chunks for i in range(len(c) - 1))

def hit(gold: str, text: str) -> bool:
    """gold 是否命中生成文本(整串子串,失败时走数值核心回退)。空 gold 一律 False。"""
    g, t = norm(gold), norm(text)
    if not g:
        return False
    return g in t or _core_hit(g, t)


QUOTE_MIN = 15
_MON = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"])}
for _m, _i in list(_MON.items()):
    _MON[_m[:3]] = _i
    _MON[_m[:4]] = _i
_MONP = "|".join(sorted(_MON, key=len, reverse=True))
_D_MDY = re.compile(r"\b(%s)\.?,?\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s+(\d{4})" % _MONP, re.I)
_D_DMY = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(%s)\.?,?\s+(\d{4})" % _MONP, re.I)
_D_CJK = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_WD = re.compile(r"\b(mon|tues|wednes|thurs|fri|satur|sun)day,?\s*", re.I)
_QUAL = re.compile(r"\b(approximately|approx|about|around|nearly|roughly|over|circa)\b"
                   r"|大约|大約|约|約|超过|超過|将近|將近|接近|逾|近")

def _dates(t: str) -> str:
    t = _WD.sub("", t)
    t = _D_MDY.sub(lambda m: "%s年%d月%d日" % (m.group(3), _MON[m.group(1).lower()],
                                             int(m.group(2))), t)
    t = _D_DMY.sub(lambda m: "%s年%d月%d日" % (m.group(3), _MON[m.group(2).lower()],
                                             int(m.group(1))), t)
    t = _D_CJK.sub(lambda m: "%s年%d月%d日" % (m.group(1), int(m.group(2)),
                                             int(m.group(3))), t)
    return t

_QPATS = [re.compile(r"^\s*>.*$", re.M),                       # markdown 引文行
          re.compile(r"[「『][^」』]{%d,}[」』]" % QUOTE_MIN),
          re.compile(r"[“][^”]{%d,}[”]" % QUOTE_MIN),
          re.compile(r"\*+[\"“][^\"”]{%d,}[\"”]\*+" % QUOTE_MIN),
          re.compile(r"[\"][^\"\n]{%d,}[\"]" % QUOTE_MIN)]

def strip_quotes(t: str) -> str:
    for p in _QPATS:
        t = p.sub(" ", t)
    return t

def norm2(t: str) -> str:
    return norm(_QUAL.sub(" ", _dates(t)))

_STOP = {"and", "or", "the", "of", "a", "an", "in", "on", "to", "的", "和", "了", "是"}
_WSPLIT = re.compile(r"[^0-9a-zÀ-ɏ]+")

def _wordseq(g: str, t: str) -> bool:
    """词序列带间隙匹配(仅空格文字):gold 各词按序出现,相邻词间最多插 1 词。
    盖住「名词短语中缀插入」类假阴(three battleships vs three dreadnought battleships)。"""
    gw = [w for w in _WSPLIT.split(g.lower()) if w]
    tw = [w for w in _WSPLIT.split(t.lower()) if w]
    if len(gw) < 2:
        return False
    for s0 in range(len(tw)):
        if tw[s0] != gw[0]:
            continue
        pos = s0
        ok = True
        for w in gw[1:]:
            nxt = -1
            for k in range(pos + 1, min(pos + 3, len(tw))):   # 间隙 ≤1 词
                if tw[k] == w:
                    nxt = k
                    break
            if nxt < 0:
                ok = False
                break
            pos = nxt
        if ok:
            return True
    return False

def hit2(gold: str, text: str):
    """→ (verdict, reason)。verdict: 1 命中 / 0 未中 / -1 gold 无效(坏题)。"""
    g = norm2(gold)
    # 坏题=纯虚词或空;单数字/单字符数值 gold(five→5、3%→3)是合法题,不许误杀
    if len(g) == 0 or g in _STOP:
        return -1, "gold 归一后为空/纯虚词(坏题,如 gold='and')"
    ta = strip_quotes(text)
    t = norm2(ta)
    if g in t:
        return 1, "主张区整串"
    # 部分日期 gold("14 July" 无年份):日期归一化会把文本侧 "14 July 1861" 改写成
    # 1861年7月14日 而 gold 侧不动(或反之),拆散匹配 ⟹ 双轨:免日期归一化整串也试一次
    g_nd = norm(_QUAL.sub(" ", gold))
    t_nd = norm(_QUAL.sub(" ", ta))
    if (g_nd != g or t_nd != t) and g_nd in t_nd:
        return 1, "主张区整串(免日期归一)"
    runs = _RUN.findall(g)
    if runs and all(r in t for r in runs):
        if len(runs) >= 2:
            return 1, "主张区数值核心(≥2串)"
        chunks = [c for c in _RUN.sub("\x00", g).split("\x00") if len(c) >= 2]
        if not chunks or any(c[i:i + 2] in t for c in chunks for i in range(len(c) - 1)):
            return 1, "主张区数值核心+锚"
    if _wordseq(_QUAL.sub(" ", _dates(gold)), _QUAL.sub(" ", _dates(ta))):
        return 1, "主张区词序列(间隙≤1)"
    return 0, "未中"


_ELL = re.compile(r"(?:\.\.\.|……|…)")

def quote_spans(text: str):
    out = []
    for p in _QPATS:
        out += [m.group(0) for m in p.finditer(text)]
    return out

def quotes_verbatim(text: str, material_norm: str) -> bool:
    """所有引文块(按省略号切段后每段 ≥12 归一字符)都必须逐字出现在材料里。"""
    for q in quote_spans(text):
        for frag in _ELL.split(q):
            fn = norm(frag)
            if len(fn) >= 12 and fn not in material_norm:
                return False
    return True

def reward2(gold: str, text: str, material_norm: str, quote_gate: bool = False) -> float:
    """默认只判主张区(judge2)。🚨quote_gate 一票否决已被实测判死(2026-08-24 三期a):
    近全对组里单条「答对但引文非逐字」拿 adv −3.87 —— 假阴性毒化教科书重演,
    49 迭代电池 −7pp。主张区判分本身已使引文零收益(被动降温),否决属过度工程;
    伪造引文改为监测指标(rolldump+quotes_verbatim 离线统计),不进奖励。"""
    v, _ = hit2(gold, text)
    if v != 1:
        return 0.0
    if quote_gate and not quotes_verbatim(text, material_norm):
        return 0.0
    return 1.0



# ---- 回归样例(取自人工核查实例)
_REG_HIT = [
    ("Angela Beyince", "credited to **Angela Beyincé**.", True),      # 变音符
    ("1968 to 1972", "built between **1968–1972**.", True),           # 区间写法
    ("七八萬", "最多七八万人", True),                                    # 繁简
    ("Eight Precepts", "observe **eight precepts**", True),           # 大小写+数词共存
    ("twenty years", "after **20 years** of work", True),             # 英文数词
    ("1897", "in **1879**.", False),                                  # 位序错必须判错
    ("距里昂341公里", "南锡距里昂的大圆距离是 **341公里**。", True),        # 描述串 gold+措辞异
    ("9個", "攻入了**9个联赛入球**。", True),                              # 繁简+单位字回退
    ("布里埃以南64公里", "距离**布里埃（Briey）**以南**64公里**。", True),  # 插入注音仍命中
    ("9個", "先发出场9场比赛。", False),                                   # 单位字不同必须判错
    ("2003年", "他在2013年3月出道", False),                                # 数字串错位必须判错
    ("GE Transportation", "built by GE Transportation in Erie.", True),   # 数词内嵌腐蚀回归
    ("prize money", "the prize money was doubled", True),                 # one⊂money 同族
    ("1974年6月28、29日", "在1974年6月28日和29日舉行", True),               # 枚举顿号防粘连
    ("身高164cm", "身高是 **164公分**。", True),                            # 单位同义
    ("5月3日出生", "生日是 **5月3日**。", True),                            # 双数字串豁免内容锚
    ("華大基因研究院", "華大基因完成定序", False),                        # 实体近失必须判错
    ("", "anything", False),
]

_REG_HIT2 = [
    # 必须修复的假阴(模型实质答对)
    ("Snowball and Napoleon", "the two pigs are **Snowball** and **Napoleon**.", 1),
    ("11 March 1945", "announced independence on **March 11, 1945**.", 1),
    ("Thursday, Oct. 1, 2020", "indicted on **October 1, 2020** on charges.", 1),
    ("马克斯·玻恩", "指導教授是**馬克斯·玻恩**（Max Born）。", 1),
    ("Eydie Gorme", "is **Eydie Gormé**.", 1),
    ("approximately 1000", "responds to **1,000** calls each year.", 1),
    ("over 1,300 hectares", "total area is **1,300 hectares**.", 1),
    ("$1700", "tuition was **$1,700**.", 1),
    ("three days", "had only **3 days** of provisions.", 1),
    ("Results were predetermined", "**results were predetermined** by WWF's writers.", 1),
    ("Vijay C Chakravarthy", "handled by **Vijay C. Chakravarthy**.", 1),
    ("1997年及1999年", "香港：**1997年**；澳门：**1999年**。", 1),
    ("three battleships", "ordered **three dreadnought battleships** in 1904.", 1),
    # 必须杀掉的假阳(主答错,gold 只在引文里)
    ("23", "**12 people** left in 1872.\n> \"12 in 1870, 23 in 1871, 24 in 1872.\"", 0),
    ("Squadron Leader Peter Jeffrey",
     "was **Sergeant Pilot Bobby Gibbes**. *\"posted to fly with Squadron Leader Peter Jeffrey, commander of No. 3\"*", 0),
    ("1920s", "opened in **1926**. \n> \"opened with electrified services in the 1920s.\"", 0),
    ("fourteen", "the balloon has **sixteen seats**. *\"Doono, Dunno, and fourteen other Mites come on board.\"*", 0),
    ("193.85", "rating was **119.3**. \n> \"He had a 193.85 passing rating which was the third highest\"", 0),
    # 引文外主张仍要认;短引号术语是答案时不能剔
    ("July 17, 1883", "visited on July 17th, 1883. **Answer: July 17, 1883.**", 1),
    ("王城", "苏丹赐封麻坡为“王城”。", 1),
    # 真错必须仍判错
    ("July 6, 1943", "birth was **June 6, 1943**.", 0),
    ("90–72", "record was **90–62**.", 0),
    ("Mocha", "the leader is **Chiffon**.", 0),
    # 坏题
    ("and", "anything at all", -1),
]

_MAT = "材料:南锡距离巴黎东部281千米,位于默尔特-摩泽尔省。1956年2月份,周恩来等人将基本建设投资由原来要求的180亿元压缩到147亿元。"
_REG_REWARD = [
    # 主张对+引文逐字 → 1
    ("281千米", "南锡距离巴黎东部 **281千米**。\n> \"南锡距离巴黎东部281千米,位于默尔特-摩泽尔省\"", 1.0),
    # 主张对+无引文 → 1
    ("281千米", "答案是 **281千米**。", 1.0),
    # 主张对+引文伪造:默认不否决(=1);quote_gate 单测于下
    ("281千米", "答案是 **281千米**。\n> \"南锡距离巴黎东部281千米,是法国最大的城市\"", 1.0),
    # 主张错+gold 只在引文 → 0(judge2 主张区)
    ("147亿", "压缩到 **140亿元**。\n> \"由原来要求的180亿元压缩到147亿元\"", 0.0),
    # 引文带省略号折叠,两段都逐字 → 1
    ("180亿元压缩到147亿", "由 **180亿元压缩到147亿**。\n> \"1956年2月份,周恩来……压缩到147亿元。\"", 1.0),
]



if __name__ == "__main__":
    bad = [(g, t, e) for g, t, e in _REG_HIT if hit(g, t) != e]
    bad += [(g, t, e) for g, t, e in _REG_HIT2 if hit2(g, t)[0] != e]
    mn = norm(_MAT)
    bad += [(g, t, e) for g, t, e in _REG_REWARD if reward2(g, t, mn) != e]
    if reward2("281千米", "答案是 **281千米**。\n> \"南锡是法国最大的城市之一啊\"", mn, quote_gate=True) != 0.0:
        bad.append(("quote_gate", "", 0))
    for g, t, e in bad:
        print("FAIL gold=%r text=%r 期望 %s" % (g, t, e))
    n = len(_REG_HIT) + len(_REG_HIT2) + len(_REG_REWARD) + 1
    print("JUDGE_REGRESS %s (%d/%d)" % ("PASS" if not bad else "FAIL", n - len(bad), n))
