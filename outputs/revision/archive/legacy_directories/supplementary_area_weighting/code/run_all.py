"""Sequential entry point."""
from run_experiments import main as run
from gradient_controls import main as gradients
from build_materials import main as materials
from verify_outputs import main as verify

if __name__=='__main__':
    run()
    gradients()
    materials()
    verify()
