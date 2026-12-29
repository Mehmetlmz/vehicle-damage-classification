import unittest
import pandas as pd
from PIL import Image
from gi35 import canvas, getgroup, phash, split, vf
class GI35Tests(unittest.TestCase):
    def test_canvas_and_hog(self):
        im=Image.new('RGB',(200,70),'#7998ab')
        self.assertEqual(canvas(im,160).size,(160,160))
        self.assertEqual(vf(canvas(im,160)).shape,(1764,))
    def test_hash_identical_pixels(self):
        a=Image.new('RGB',(90,90),'red')
        self.assertEqual(phash(a),phash(a.copy()))
    def test_same_day_same_group(self):
        self.assertEqual(getgroup('01022020_082302image12.jpg'),getgroup('01022020_183105image136.jpg'))
        self.assertNotEqual(getgroup('01022020_082302image12.jpg'),getgroup('02022020_082302image12.jpg'))
        self.assertIsNone(getgroup('bad.jpg'))
    def test_group_disjoint_and_reproducible(self):
        f=pd.DataFrame([(f'g{j}',y) for j in range(67) for y in range(3) for _ in range(2)],columns=['group','y'])
        a=split(f); self.assertEqual(a.groupby('group').split.nunique().max(),1)
        pd.testing.assert_frame_equal(a,split(f))
        self.assertGreaterEqual(a.groupby(['split','y']).size().min(),5)
if __name__=='__main__':unittest.main()
