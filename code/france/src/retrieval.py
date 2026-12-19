"""Independent name, address, typo and phonetic routes with a heuristic reranker."""
from __future__ import annotations

import math
import json
import re
from pathlib import Path
from collections import defaultdict, OrderedDict
from functools import lru_cache
from itertools import combinations
import numpy as np

from rapidfuzz.fuzz import ratio, token_set_ratio
from .index import addr_key, connect, country_token
from .normalize import ADDR_STOP, grams, record, skeleton, set_aliases, ocr_view

ROUTES = ("exact_name", "exact_address", "name", "address", "mixed", "grams", "phonetic", "bridge")


class Retriever:
    def __init__(self, path, candidates=64, route_k=32, bridge=2, low_memory=False):
        manifest=Path(path).with_suffix(".json")
        if manifest.exists():
            set_aliases(json.loads(manifest.read_text(encoding="utf-8")).get("aliases",{}).get("mapping",{}))
        self.con = connect(path, readonly=True,cache_mb=16 if low_memory else 96)
        schema=self.con.execute("SELECT sql FROM sqlite_master WHERE name='search'").fetchone()[0]
        # Contentless + detail=none stores no phrase instances: bm25() is always
        # -0.0. Its expensive corpus-wide IDF calculation cannot rank anything.
        # The legacy rank sort returns the rowid tie order; retain that order
        # directly, so existing models/candidates/checkpoints remain compatible.
        self.zero_rank_index=bool(re.search(r"content\s*=\s*''",schema,re.I) and
                                  re.search(r"detail\s*=\s*none",schema,re.I))
        self.candidates, self.route_k, self.bridge = candidates, route_k, bridge
        self.total = self.con.execute("SELECT max(rid) FROM records").fetchone()[0] or 1
        cache_tokens=30000 if low_memory else 150000
        self.df = lru_cache(maxsize=cache_tokens)(self._df)
        self.record_limit=6000 if low_memory else 20000
        self._records=OrderedDict()
        self.frequency_con=None
        self.compact_frequency=None
        from .speed_cache import ready, paths, compact_path, CompactFrequency
        if (compact_path(path)/'complete.json').exists():
            self.compact_frequency=CompactFrequency(path)
        elif ready(path):
            self.frequency_con=connect(paths(path)[0],readonly=True,cache_mb=16)
        self.idf = lru_cache(maxsize=cache_tokens)(self.idf)
        self.country_codes=None
        from .speed_cache import country_path, identity
        country_root=country_path(path)
        if (country_root/'complete.json').exists():
            meta=json.loads((country_root/'complete.json').read_text(encoding='utf-8'))
            if meta['identity']!=identity(path):
                raise ValueError('Stale country cache')
            self.country_labels=meta['countries']
            self.country_codes=np.load(country_root/'codes.npy',mmap_mode='r')

    def _df(self, token):
        if self.compact_frequency is not None:
            return self.compact_frequency.get(token)
        elif self.frequency_con is None:
            row = self.con.execute("SELECT doc FROM vocab WHERE term=?", (token,)).fetchone()
        else:
            row = self.frequency_con.execute("SELECT doc FROM frequency WHERE term=?", (token,)).fetchone()
        return row[0] if row else 0

    def close(self):
        self.con.close()
        if self.frequency_con is not None:
            self.frequency_con.close()
        if self.compact_frequency is not None:
            self.compact_frequency.close()
        if self.country_codes is not None:
            self.country_codes._mmap.close()

    def get(self,rid):
        if rid in self._records:
            self._records.move_to_end(rid)
            return self._records[rid]
        value=self._get(rid)
        self._cache_record(rid,value)
        return value

    def _cache_record(self,rid,value):
        self._records[rid]=value
        if len(self._records)>self.record_limit:
            self._records.popitem(last=False)

    def prefetch(self,rids):
        missing=[rid for rid in rids if rid not in self._records]
        for start in range(0,len(missing),900):
            keys=missing[start:start+900]
            query='SELECT rid,entity_id,business_name,business_address,country FROM records WHERE rid IN ('+','.join('?' for _ in keys)+')'
            for rid,eid,name,addr,country in self.con.execute(query,keys):
                self._cache_record(rid,record({'entity_id':eid,'business_name':name,'business_address':addr,'country':country}))

    def idf(self, token):
        return math.log1p(self.total / (1 + self.df(token)))

    def _get(self, rid):
        row = self.con.execute("SELECT entity_id,business_name,business_address,country FROM records WHERE rid=?", (rid,)).fetchone()
        return record(dict(zip(("entity_id", "business_name", "business_address", "country"), row)))

    def by_id(self, eid):
        row = self.con.execute("SELECT rid FROM records WHERE entity_id=?", (eid,)).fetchone()
        return self.get(row[0]) if row else None

    def rare(self, tokens, k, cap=50000):
        scored = [(self.df(t), t) for t in set(tokens)]
        return [t for df, t in sorted(scored) if 0 < df <= cap][:k]

    def query(self, expression, country, limit=None):
        if not expression:
            return []
        if self.zero_rank_index and self.country_codes is not None:
            code=self.country_labels.get(country)
            if code is None:
                return []
            limit=limit or self.route_k
            cursor=self.con.execute('SELECT rowid FROM search WHERE search MATCH ? ORDER BY rowid',(expression,))
            found=[]
            try:
                while chunk:=cursor.fetchmany(64):
                    rids=np.fromiter((r[0] for r in chunk),dtype=np.int64,count=len(chunk))
                    found.extend(rids[self.country_codes[rids]==code].tolist())
                    if len(found)>=limit:
                        break
            finally:
                cursor.close()
            return found[:limit]
        if self.zero_rank_index:
            # FTS emits the same rowid order. Filtering against the stored country
            # avoids intersecting the very large country-token posting each time.
            # CROSS JOIN keeps FTS first instead of scanning every country record.
            return [rid for (rid,) in self.con.execute(
                'SELECT search.rowid FROM search CROSS JOIN records AS r ON r.rid=search.rowid '
                'WHERE search MATCH ? AND r.country=? ORDER BY search.rowid LIMIT ?',
                (expression,country,limit or self.route_k))]
        expression = f'"{country_token(country)}" AND ({expression})'
        order="rowid" if self.zero_rank_index else "rank"
        return [rid for (rid,) in self.con.execute(
            f"SELECT rowid FROM search WHERE search MATCH ? ORDER BY {order} LIMIT ?", (expression, limit or self.route_k))]

    @staticmethod
    def either(tokens):
        return " OR ".join(f'"{t}"' for t in tokens)

    def lookup(self, r, key, value, limit=160):
        if not value:
            return []
        return [x[0] for x in self.con.execute(
            f"SELECT rid FROM records WHERE country=? AND {key}=? ORDER BY rid LIMIT ?", (r.country, value, limit))]

    def cheap(self, a, b):
        n = ratio(a.c, b.c) / 100 if a.c and b.c else 0
        ns = token_set_ratio(a.c, b.c) / 100 if a.c and b.c else 0
        ad = token_set_ratio(a.a, b.a) / 100 if a.a and b.a else 0
        aj = len(a.addr_tokens & b.addr_tokens) / max(1, len(a.addr_tokens | b.addr_tokens))
        # Address evidence can recover a transliteration/DBA even with weak names.
        return max(.62*n + .23*ad + .15*aj, .50*ns + .35*ad + .15*aj,
                   .80*aj + .20*n)

    def generate(self, a):
        hits = defaultdict(dict)
        scores={}
        def score(rid):
            if rid not in scores:
                scores[rid]=self.cheap(a,self.get(rid))
            return scores[rid]
        def add(ids, route):
            for rank, rid in enumerate(ids, 1):
                hits[rid][route] = min(rank, hits[rid].get(route, 1e9))

        add(self.lookup(a, "core", a.c), "exact_name")
        add(self.lookup(a, "addrkey", addr_key(a)), "exact_address")
        nt = self.rare(["n"+t for t in a.name_tokens|frozenset(a.alias_name.split())|frozenset(ocr_view(a.c).split())], 4)
        at = self.rare(["a"+t for t in a.addr_tokens|frozenset(a.alias_addr.split()) if t not in ADDR_STOP and not t.isdigit()], 5)
        nums = self.rare(["a"+t for t in a.numbers], 3, cap=100000)
        add(self.query(self.either(nt), a.country), "name")
        # Two address terms or a distinctive term with a number; not a whole city.
        ax = [f'"{x}" AND "{y}"' for x,y in list(combinations(at[:4], 2))[:6]]
        if at and nums:
            ax.append(f"({self.either(at[:2])}) AND ({self.either(nums)})")
        if len(at) == 1:
            ax.append(f'"{at[0]}"')
        add(self.query(" OR ".join(f"({x})" for x in ax), a.country), "address")
        if nt and (at or nums):
            add(self.query(f"({self.either(nt)}) AND ({self.either(at + nums)})", a.country), "mixed")
        gt = self.rare(["g"+g for g in grams(a.name)], 8, cap=200000)
        gx = [f'"{x}" AND "{y}"' for x,y in list(combinations(gt[:5], 2))[:10]]
        if gx:
            add(self.query(" OR ".join(f"({x})" for x in gx), a.country), "grams")
        pt = self.rare(["p"+skeleton(t) for t in a.name_tokens if len(skeleton(t)) >= 3], 3)
        if pt:
            add(self.query(self.either(pt), a.country), "phonetic")
        self.prefetch(hits)
        preliminary = sorted(hits, key=lambda rid: (-score(rid), rid))
        # One bounded expansion: a clean alternate spelling can lead to more duplicates.
        for rid in preliminary[:self.bridge]:
            b = self.get(rid)
            if score(rid) >= .72:
                add(self.lookup(b, "core", b.c, 48), "bridge")
                add(self.lookup(b, "addrkey", addr_key(b), 48), "bridge")
        self.prefetch(hits)
        ranked = sorted(hits, key=lambda rid: (-score(rid), rid))
        # Preserve representation from both sources without one-to-one matching.
        per_source = max(1, self.candidates // 2)
        picked = []
        for prefix in ("S2-", "S3-"):
            picked.extend([rid for rid in ranked if self.get(rid).id.startswith(prefix)][:per_source])
        picked_set = set(picked)
        picked.extend([rid for rid in ranked if rid not in picked_set][:self.candidates-len(picked)])
        return [(self.get(rid), hits[rid]) for rid in sorted(picked, key=lambda rid: (-score(rid),rid))]
