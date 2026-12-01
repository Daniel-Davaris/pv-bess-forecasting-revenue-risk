from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from pulp import PULP_CBC_CMD, LpMaximize, LpStatusOptimal, LpStatusNotSolved, LpSolutionOptimal

class PreciseCBC(PULP_CBC_CMD):
    def actualSolve(self, lp, **kwargs):
        if lp.isMIP():
            raise ValueError('PreciseCBC is for the continuous dispatch LP only.')
        with tempfile.TemporaryDirectory(prefix='dispatch_cbc_') as directory:
            directory = Path(directory)
            mps, solution, binary, log = [directory / name for name in ('model.mps', 'solution.sol', 'solution.bin', 'solver.log')]
            variables, variable_names, constraint_names, _ = lp.writeMPS(str(mps), rename=1)
            command = [self.path, str(mps)]
            if lp.sense == LpMaximize:
                command.append('-max')
            if self.timeLimit is not None:
                command += ['-seconds', str(self.timeLimit)]
            command += ['-threads', '1', '-timeMode', 'elapsed', '-initialSolve',
                        '-saveSolution', str(binary), '-printingOptions', 'all', '-solution', str(solution)]
            with log.open('w') as output:
                subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True,
                               timeout=self.timeLimit + 30 if self.timeLimit else None)
            status, _, _, _, _, solution_status = self.readsol_MPS(
                str(solution), lp, variables, variable_names, constraint_names)
            if status == LpStatusOptimal and solution_status != LpSolutionOptimal:
                status = LpStatusNotSolved
            lp.assignStatus(status, solution_status)
            if status != LpStatusOptimal:
                return status
            contents = binary.read_bytes()
            rows, columns, objective = struct.unpack('=iid', contents[:16])
            if rows != len(constraint_names) or columns != len(variables) or len(contents) != 16 + 16 * (rows + columns):
                raise ValueError('CBC binary solution dimensions do not match the dispatch LP.')
            values = np.frombuffer(contents, dtype=np.float64, offset=16)
            if not np.isfinite(values).all() or not np.isfinite(objective):
                raise ValueError('CBC returned non-finite dispatch values.')
            lp.assignVarsVals({variable.name: float(amount) for variable, amount in
                               zip(variables, values[2 * rows:2 * rows + columns])})
            lp.assignVarsDj({variable.name: float(amount) for variable, amount in
                             zip(variables, values[2 * rows + columns:])})
            names = list(constraint_names)
            lp.assignConsPi(dict(zip(names, values[rows:2 * rows])))
            lp.assignConsSlack(dict(zip(names, values[:rows])), activity=True)
            return status
