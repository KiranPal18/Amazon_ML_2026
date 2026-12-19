import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.validate_fast import validate_numeric


class FastValidation(unittest.TestCase):
    def test_strict_checks_and_source_id_separation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'test').mkdir()
            with (root/'test/test_source1.tsv').open('w',encoding='utf-8',newline='') as f:
                writer=csv.writer(f,delimiter='\t')
                writer.writerow(['entity_id','business_name','business_address','country'])
                writer.writerows([['S1-1','A','1 Road','France'],['S1-2','B','2 Road','France']])
            con=sqlite3.connect(':memory:')
            con.execute('CREATE TABLE records(entity_id TEXT)')
            con.executemany('INSERT INTO records VALUES (?)',[('S2-1',),('S3-1',),('S2-3',)])
            m=root/'matching.tsv'; c=root/'candidate.tsv'
            def write(mbody,cbody):
                m.write_text('source1_entity_id\tmatched_entity_ids\n'+mbody,encoding='utf-8')
                c.write_text('source1_entity_id\tcandidate_entity_ids\n'+cbody,encoding='utf-8')
            write('S1-1\tS3-1\nS1-2\t\n','S1-1\tS2-1,S3-1\nS1-2\tS2-3\n')
            self.assertTrue(validate_numeric(root,m,c,con))
            bad_cases=[
                ('S1-1\tS3-3\nS1-2\t\n','S1-1\tS3-3\nS1-2\t\n'), # Unknown S3 ID with existing S2 number.
                ('S1-1\t\nS1-1\t\n','S1-1\t\nS1-1\t\n'),
                ('S1-1\t\n','S1-1\t\n'),
                ('S1-9\t\nS1-2\t\n','S1-9\t\nS1-2\t\n'),
                ('S1-1\tS2-1\nS1-2\t\n','S1-1\tS3-1\nS1-2\t\n'),
                ('S1-1\t\nS1-2\t\n','S1-1\tS2-1,S2-1\nS1-2\t\n'),
                ('S1-1\t\nS1-2\t\n','S1-1\tS2-01\nS1-2\t\n'),
                ('S1-1\t\nS1-2\t\n','S1-1\tS1-1\nS1-2\t\n'),
            ]
            for mb,cb in bad_cases:
                with self.subTest(matching=mb,candidate=cb):
                    write(mb,cb)
                    with self.assertRaises(ValueError):
                        validate_numeric(root,m,c,con)
            con.close()


if __name__=='__main__':
    unittest.main()
