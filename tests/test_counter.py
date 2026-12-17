import unittest
import cv2 as cv
import numpy as np
from counter import analyze,render


def blank():
    return np.full((400,650,3),245,np.uint8)


class CounterTest(unittest.TestCase):
    def test_separate_items(self):
        image = blank()
        for y in (70,190,310):
            for x in (70,220,370,520):
                cv.circle(image,(x,y),20,(25,25,25),-1)
        result = analyze(image)
        self.assertEqual(result.total,12)
        self.assertEqual(result.uncertain,0)
        self.assertEqual(render(image,result).shape,image.shape)

    def test_touching(self):
        image = blank()
        for x,y in ((60,60),(200,180),(240,180),(280,180)):
            cv.circle(image,(x,y),20,(30,30,30),-1)
        result = analyze(image)
        self.assertEqual(result.total,4)
        self.assertEqual(result.uncertain,1)

    def test_multiple_projections(self):
        image = blank()
        # One side view and two wide views of the same hypothetical object.
        cv.rectangle(image,(30,30),(38,100),(30,30,30),-1)
        cv.rectangle(image,(110,30),(145,100),(30,30,30),-1)
        cv.rectangle(image,(250,30),(285,100),(30,30,30),-1)
        result = analyze(image,reference_points=[(34,50),(125,50)])
        self.assertEqual(result.total,3)
        self.assertEqual(len(result.references),2)
        self.assertEqual(result.uncertain,0)
        # With one side-view reference, wide components must be flagged,
        # not presented as an exact count.
        res = analyze(image,reference_points=[(34,50)])
        self.assertGreaterEqual(res.uncertain,2)

    def test_rotation(self):
        image=blank()
        for x,y,angle in [(70,70,0),(190,150,60),(330,230,105)]:
            box=cv.boxPoints(((x,y),(48,16),angle)).astype(np.int32)
            cv.fillConvexPoly(image,box,(35,35,35))
        self.assertEqual(analyze(image).total,3)

    def test_empty(self):
        self.assertEqual(analyze(blank()).total,0)

    def test_border(self):
        image=blank()
        cv.circle(image,(60,60),20,(30,30,30),-1)
        cv.circle(image,(0,180),20,(30,30,30),-1)
        self.assertEqual(analyze(image).uncertain,1)

    def test_dark_background(self):
        image=255-blank()
        for x in (70,150,230):
            cv.circle(image,(x,100),20,(220,220,220),-1)
        self.assertEqual(analyze(image).total,3)

    def test_center_roi_ignores_foreign_edges_and_speck(self):
        image = blank()
        cv.rectangle(image,(0,0),(75,399),(0,0,0),-1)
        cv.rectangle(image,(580,0),(649,399),(30,30,30),-1)
        cv.circle(image,(140,130),5,(0,0,0),-1)
        for x in (260,370):
            cv.circle(image,(x,200),25,(25,25,25),-1)
        result = analyze(image,roi_percent=70)
        self.assertEqual(result.total,2)
        self.assertEqual(len(result.regions),2)
        self.assertIsNone(result.region_at(20,200))
        self.assertIsNotNone(result.region_at(260,200))

    def test_gradient_background(self):
        gradient = np.linspace(105,245,650,dtype=np.uint8)
        image = np.repeat(np.tile(gradient,(400,1))[:,:,None],3,axis=2)
        for x in (220,380):
            cv.circle(image,(x,200),25,(20,20,20),-1)
        result = analyze(image,roi_percent=70)
        self.assertEqual(result.total,2)
        self.assertEqual(len(result.regions),2)

    def test_roi_boundary_does_not_count_cut_object(self):
        image=blank()
        cv.circle(image,(300,200),25,(0,0,0),-1)
        cv.circle(image,(98,200),23,(0,0,0),-1)
        result=analyze(image,roi_percent=70)
        self.assertEqual(result.total,1)
        self.assertTrue(any(r.touches_border and r.count==0 for r in result.regions))

    def test_joined_pair_is_only_an_estimate_without_reference(self):
        image=blank()
        cv.circle(image,(300,200),30,(0,0,0),-1)
        cv.circle(image,(358,200),30,(0,0,0),-1)
        result=analyze(image,roi_percent=70)
        self.assertTrue(result.has_estimate)
        self.assertEqual(result.total,2)
        self.assertTrue(result.estimated_without_reference)
        self.assertEqual(result.references,[])
        self.assertEqual(result.uncertain,1)


if __name__ == "__main__":
    unittest.main()
