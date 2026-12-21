"""Rebuild the P-series numeric example; """
from build_complete_example import main as records
from complete_example_materials import main as materials
from verify_complete_example import main as verify

if __name__=='__main__':
    records()
    materials()
    verify()
