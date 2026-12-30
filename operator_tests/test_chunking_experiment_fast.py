import unittest
import numpy as np
from evaluations.chunking_experiment_fast import recursive_windows,semantic_windows,parent_children,parent_rank
class Fake:
    def encode(self,x,normalize_embeddings=True):
        return np.eye(len(x))
class FastChunkTests(unittest.TestCase):
    def test_recursive_bounds_and_coverage(self):
        t="\n".join("word "+str(i) for i in range(200))
        chunks=recursive_windows(t,100,15)
        self.assertTrue(all(len(c)<=100 and c in t for c in chunks))
        self.assertTrue(all("word "+str(i) in " ".join(chunks) for i in range(200)))
    def test_without_overlap(self):
        t="A sentence. Another sentence. Last."
        parts=recursive_windows(t,14,0)
        self.assertEqual("".join("".join(parts).split()),"".join(t.split()))
    def test_semantic_substrings(self):
        t="First topic. Second topic. Third topic."
        pieces=semantic_windows(t,Fake(),800)
        self.assertTrue(all(c in t for c in pieces))
        self.assertEqual("".join("".join(pieces).split()),"".join(t.split()))
    def test_long_semantic_units(self):
        t="abc "*300
        pieces=semantic_windows(t,Fake(),60)
        self.assertTrue(all(len(c)<=60 and c in t for c in pieces))
        self.assertEqual("".join("".join(pieces).split()),"".join(t.split()))
    def test_parent_dedup(self):
        parents=[{"filename":"a","chunk_id":"1","text":"word "*100},{"filename":"a","chunk_id":"2","text":"next"}]
        children=parent_children(parents,100)
        self.assertEqual(parent_rank(children,list(range(len(children)))),[0,1])
if __name__=="__main__":unittest.main()
