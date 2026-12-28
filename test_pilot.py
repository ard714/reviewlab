import unittest
from pilot import simulate,features,split,evidence,SLOTS
class CutoffTest(unittest.TestCase):
    def setUp(self):
        self.db=simulate(days=10)
    def tearDown(self):
        self.db.close()
    def test_later_events(self):
        a=features(self.db,450)
        self.db.execute('DELETE FROM pay WHERE id>450')
        self.assertEqual(a,features(self.db,450))
    def test_outcomes_are_hidden(self):
        a=features(self.db,1800)
        self.db.execute('DROP TABLE outcome')
        self.assertEqual(a,features(self.db,1800))
    def test_delayed_labels(self):
        self.assertEqual(len(split(self.db,0,10,9)),2*SLOTS)
    def test_shared_device(self):
        self.db.execute('DELETE FROM pay')
        self.db.executemany('INSERT INTO pay VALUES(?,?,?,?,?)',[
            (0,8,1,2,120),(1401,3,1,2,300),(1402,3,1,2,500),(1403,6,4,2,120),
            (1404,5,1,2,180),(1405,5,1,2,190),(1406,9,1,2,130)])
        self.assertEqual(features(self.db,1405)[1:],[1,1,2,1])
        self.assertEqual(evidence(self.db,1405),[1402,1401,1403])
if __name__=='__main__': unittest.main()
