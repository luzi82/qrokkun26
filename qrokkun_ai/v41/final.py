"""Thin Pv41 fixed coefficient entrypoint."""
from qrokkun_ai.v40.final import main as shared_main
def main(argv=None):
    return shared_main(argv, role="Pv41")
if __name__=="__main__": raise SystemExit(main())
