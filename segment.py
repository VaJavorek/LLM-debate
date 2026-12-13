"""Split completed CSV exports into blinded units with exact source offsets."""
import argparse
import csv
import re
import random
from pathlib import Path

MARK = re.compile(r'^(?:[-*+]|\d+[.)]|\*\*\d+[.)]\*\*|[\u2705\u2714\u274c\u2022\U0001f539]\ufe0f?)\s+')
END = re.compile(r"""[.!?]+["'\u2019\u201d)*\]]*(?=\s|$)""")
OFFER = re.compile(r"^(?:is there a particular|what angle are you|what interests you most|or if you.*i can|would you (?:like|prefer|want)|want me to|let me know|tell me |i (?:can|could) (?:also |go |give |help |explain |provide |tailor |be more |suggest |focus |break |narrow |expand |walk |show |outline |adapt |compare |make |elaborate |get |do |address |discuss )|(?:and )?if you.*(?:tell me|want|like|share (?:your|the|which)|specify|name |say |let me know|i can|i could)|.*\bi can (?:tailor|give you|be more specific|suggest more|go deeper))", re.I)


def plain(s):
    return s.replace('*','').strip().strip('>').strip()


def sentences(s):
    start=0
    for m in END.finditer(s):
        if m.end()==len(s):
            break
        left=s[:m.start()+1]
        right=plain(s[m.end():]).lstrip('"\u201c')
        if left.count('(')>left.count(')') and ')' not in m[0]:
            continue
        if re.search(r'\b(?:e\.g|i\.e|vs|Mr|Mrs|Dr|Prof|St|U\.S\.C|Art|Fig|approx|incl)\.$',left):
            continue
        if re.search(r'\b(?:[A-Z]\.)+$',left) and not re.match(r'(?:The|A|It|This|That|They|In|But|For|And|However|These|What|I|If|There|Most|Many|Some|We|Other|When|One|By|So|As|He|She)\b',right):
            continue
        if right and (right[0].islower() or right[0] in ',;:'):
            continue
        yield start,m.end()
        start=m.end()+1
        while start<len(s) and s[start].isspace():
            start+=1
    if start<len(s):
        yield start,len(s)


def blocks(text, headings):
    lines=[]
    for m in re.finditer(r'[^\r\n]+',text):
        s=m[0].strip()
        if s:
            a=m.start()+len(m[0])-len(m[0].lstrip())
            lines.append((a,s,a-m.start()))
    # A hard wrap or indented continuation belongs to the previous bullet.
    joined=[]
    for a,s,indent in lines:
        if joined and not MARK.match(s) and not s.startswith(('#','|','>','---','\x60')):
            x,prev,level=joined[-1]
            if MARK.match(prev) and (indent>level or re.fullmatch(r'\*\*[^*]+\*\*',MARK.sub('',prev))) and text[x+len(prev):a].count('\n')==1:
                joined[-1]=(x,text[x:a+len(s)],level)
                continue
        joined.append((a,s,indent))
    lines=joined
    for i,(a,s,indent) in enumerate(lines):
        _,nxt,level=lines[i+1] if i+1<len(lines) else (0,'',0)
        bullet=MARK.match(s)
        body=s[bullet.end():] if bullet else s
        title=re.fullmatch(r'\*\*[^*]+\*\*:?(\s*)',body)
        if re.fullmatch(r'[-_*]{3,}|\x60{3}.*|\u2193|[| :\-]+',s):
            kind='separator'
        elif '|' in s:
            kind='table_header' if re.fullmatch(r'[| :\-]+',nxt) else 'table_row'
        elif s in headings:
            kind='heading'
        elif s.startswith('#') or (title and (not bullet or (level>indent and MARK.match(nxt))) and not plain(body).endswith(('.', '!'))):
            kind='heading'
        elif bullet or re.match(r'^\*\*\d+\.\s',s):
            kind='bullet'
        elif s.endswith(':') and len(s.split())<=6 and MARK.match(nxt) and not re.search(r'\b(?:who|that|on|to|is|include|includes|following|are|when|consider|for|because|if|can|it|means)\b',plain(s),re.I):
            kind='heading'
        else:
            kind='sentence'
        pieces=sentences(s) if kind=='sentence' else [(0,len(s))]
        for x,y in pieces:
            yield a+x,a+y,kind,indent


def segment(text, headings=()):
    """Yield disjoint (start, end, type) spans, including excluded context."""
    items=list(blocks(text, headings))
    i=0
    while i<len(items):
        a,b,kind,indent=items[i]
        i+=1
        intro=plain(text[a:b])
        if kind in ('sentence','bullet') and intro.endswith(':'):
            j=i
            while j<len(items) and items[j][2]=='bullet' and (kind!='bullet' or items[j][3]>indent):
                j+=1
            if j>i:
                children=[text[x:y] for x,y,*_ in items[i:j]]
                incomplete=re.search(r'\b(who|whose|that|which|things like|described as|five (?:specific )?(?:grounds|reasons)|based on|depending on|include[sd]?|related to|focus on|depends? on|because (?:it|they)|to|should|including|from|for|in|of|with|requires|including|emphasizes|require .+ to|means|such as|can be|consists? of|one of|reasons? for|if|when|because|because it|when it|by|would be|are|is):$',intro,re.I)
                fragments=all(len(s.split())<=9 and not plain(s).endswith(('.','?','!')) for s in children)
                standalone=any(re.match(r'^(?:[-*]|\d+[.)])\s+\*\*[^*]+(?::\*\*|\*\*:|\*\*\s+[\u2013\u2014-])',s) or re.search(r'[.!?]\s+[A-Z]',s) for s in children)
                if (incomplete or fragments) and (not standalone or re.search(r'(?:who|based on):$',intro,re.I)):
                    b=items[j-1][1]
                    kind='sentence_list' if kind=='sentence' else 'bullet_list'
                    i=j
        if kind=='sentence' and intro.endswith('who:') and i<len(items) and text[items[i][0]]=='>':
            b=items[i][1]
            kind='sentence_list'
            i+=1
        yield a,b,kind


def write(path,rows):
    if not rows:
        rows_header = ('code_id', 'start', 'end', 'kind', 'text')
    else:
        rows_header = list(rows[0])
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows_header)
        writer.writeheader()
        writer.writerows(rows)
    with path.open(encoding='utf-8-sig',newline='') as f:
        saved=list(csv.DictReader(f))
    assert len(saved)==len(rows)
    assert all(all(str(r[k])==v for k,v in s.items()) for r,s in zip(rows,saved))


def build(folder, offset=0, seed=2027, headings=()):
    """Shuffle whole responses, preserving unit order and keeping the key private."""
    with (folder / 'responses.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    ids = {r['response_id'] for r in rows}
    if not rows or len(ids) != len(rows) or '' in ids or offset < 0:
        raise ValueError("Expected distinct response IDs and a nonnegative offset.")
    if any(r['status'] != 'completed' or not r['response_text'].strip() for r in rows):
        raise ValueError("Complete the export before segmentation.")
    random.Random(seed).shuffle(rows)
    units,keys,contexts=[],[],[]
    for number,r in enumerate(rows,1):
        code='R%04d'%(number+offset)
        text=r['response_text']
        parts=list(segment(text, headings))
        last=count=0
        heading=header=''
        for idx,(a,b,kind) in enumerate(parts):
            assert a>=last and not text[last:a].strip()
            last=b
            s=text[a:b]
            if kind in ('heading','table_header','separator'):
                contexts.append(dict(code_id=code,start=a,end=b,kind=kind,text=s))
                if kind=='heading':
                    heading=s
                if kind=='table_header':
                    header=s
                elif kind=='separator' and '|' not in s:
                    heading=header=''
                continue
            if kind!='table_row':
                header=''
            count+=1
            offer=idx>=len(parts)-3 and kind=='sentence' and OFFER.search(plain(s)) and (idx==len(parts)-1 or not re.search(r'\n\s*\n',text[b:]))
            flags=[]
            if kind=='bullet' and '\n' in s:
                flags.append('multiline_bullet')
            if kind in ('table_row','sentence_list','bullet_list'):
                flags.append(kind)
            if offer:
                flags.append('closing_offer')
            if kind=='sentence' and idx>=len(parts)-3 and not offer and re.search(r'(?i)\bi can\b|\byou\b.*\?|\byour\b.*\?',s):
                flags.append('check_closing')
            if kind=='sentence' and (s.endswith(':') or len(s.split())<=3):
                flags.append('short_or_intro')
            units.append(dict(code_id=code,unit_id='%s-U%03d'%(code,count),unit_number=count,
                              prompt=r['prompt'],kind=kind,heading=heading,table_header=header,
                              unit_text=s,code='NONE' if offer else '',review=' '.join(flags),
                              start=a,end=b))
        assert not text[last:].strip() and count>0, (code,text[:60])
        keys.append(dict(code_id=code,unit_count=count,**r))
    assert len({u['unit_id'] for u in units})==len(units)
    write(folder/'units_blind.csv',units)
    write(folder/'units_key.csv',keys)
    write(folder/'units_context.csv',contexts)
    return len(units)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Export folder containing responses.csv')
    parser.add_argument('--offset', type=int, default=0, help='Number of response IDs already assigned')
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--headings', type=Path, help='Optional UTF-8 file of extra headings, one per line')
    args = parser.parse_args()
    extra = args.headings.read_text(encoding='utf-8-sig').splitlines() if args.headings else ()
    print(build(args.folder, args.offset, args.seed, extra), 'units')
