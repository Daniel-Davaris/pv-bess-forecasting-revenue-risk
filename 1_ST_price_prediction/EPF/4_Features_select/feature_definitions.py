import ast
import copy
import re

def raw_formula(column):

    column = re.sub(r'^(predispatch_(?:meteredmwflow|mwflow))_.+(_h\d+)$', r'\1_{interconnector}\2', column)
    column = re.sub(r'\b(?:nsw|qld|vic|sa|tas)(?=_|$)|(?<=_)(?:nsw|qld|vic|sa|tas)(?=_|$)', '{region}', column)
    column = re.sub(r'(?<=_)(?:sydney|brisbane|melbourne|adelaide)(?=_|$)', '{city}', column)
    return re.sub(r'_h\d+$', '_h{horizon}', column)

def normalize_formula(template):

    template = re.sub(r'_\d+(?:h|d|w|m)(?=_|$)', '_{window}', template)
    template = re.sub(r'_lag\d+$', '_lag_{lag}', template)
    return template

def template_expression(key):

    if isinstance(key, ast.Constant):
        return copy.deepcopy(key)
    if not isinstance(key, ast.JoinedStr):
        raise ValueError(f'Unsupported output key: {ast.unparse(key)}')
    parts = []
    for part in key.values:
        if isinstance(part, ast.Constant):
            parts.append(copy.deepcopy(part))
            continue
        expr = ast.unparse(part.value)
        placeholder = None
        if expr in ('R', 'r', 'REGION', 'variables.TARGET_REGION'):
            placeholder = 'region'
        elif expr in ('C', 'c', 'CITY', 'variables.CITY'):
            placeholder = 'city'
        elif expr == 'ic':
            placeholder = 'interconnector'
        elif expr == 'k':
            placeholder = 'horizon'
        elif expr in ('lag', 'offset', 'threshold'):
            placeholder = expr
        elif expr in ('w', 'lab', 'annual_context', 'lookback_h') or 'variables.PER_' in expr or expr == 'variables.HALF_HOUR':
            placeholder = 'window'
        elif isinstance(part.value, ast.IfExp) and 'offset' in expr:

            parts.append(ast.Constant(''))
            continue
        if placeholder:
            parts.append(ast.Constant('{' + placeholder + '}'))
        elif expr in ('col', 'other_col'):
            value = ast.Call(ast.Name('_report_raw_formula', ast.Load()), [copy.deepcopy(part.value)], [])
            if expr == 'other_col':
                value = ast.Call(ast.Attribute(value, 'replace', ast.Load()),
                                 [ast.Constant('{region}'), ast.Constant('{other_region}')], [])
            parts.append(ast.FormattedValue(value, -1))
        else:

            parts.append(copy.deepcopy(part))
    return ast.JoinedStr(parts)

def definition_text(function, assignment):

    def loaded(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}

    bindings = []
    for node in ast.walk(function):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {t.id for t in targets if isinstance(t, ast.Name)}
            if names and node.value is not None:
                bindings.append((node, names, loaded(node.value), ast.unparse(node)))
        elif isinstance(node, ast.For):
            names = {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
            bindings.append((node, names, loaded(node.iter), f'for {ast.unparse(node.target)} in {ast.unparse(node.iter)}'))
    needed = loaded(assignment) - {'new_cols', 'out'}
    included = {}
    changed = True
    while changed:
        changed = False
        for node, names, dependencies, text in bindings:
            if names & needed and id(node) not in included:
                included[id(node)] = (node.lineno, text)
                needed |= dependencies
                changed = True
    context = [text for _, text in sorted(included.values())]
    return '; '.join(context + [ast.unparse(assignment)])

def trace_function(function, namespace, frame, filename):

    records = {}
    definitions = {}

    def record(column, template, definition_id):
        formula = normalize_formula(template)
        records[column] = formula
        definitions.setdefault(formula, set()).add(texts[definition_id])

    texts = []

    class TraceOutputs(ast.NodeTransformer):
        def visit_Assign(self, node):
            return self.trace(node, node.targets)

        def visit_AnnAssign(self, node):
            return self.trace(node, [node.target])

        def trace(self, node, targets):
            additions = []
            for target in targets:
                if not (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                        and target.value.id in ('new_cols', 'out')):
                    continue
                definition_id = len(texts)
                texts.append(definition_text(function, node))
                additions.append(ast.Expr(ast.Call(ast.Name('_report_record', ast.Load()),
                    [copy.deepcopy(target.slice), template_expression(target.slice), ast.Constant(definition_id)], [])))
            return [node, *additions]

    traced = TraceOutputs().visit(copy.deepcopy(function))
    module = ast.fix_missing_locations(ast.Module(body=[traced], type_ignores=[]))
    scope = dict(namespace, _report_record=record, _report_raw_formula=raw_formula)
    exec(compile(module, filename, 'exec'), scope)
    output = scope[function.name](frame)
    missing = set(output.columns) - set(records)
    if missing:
        raise ValueError(f'{function.name}: outputs without formula definitions: {sorted(missing)}')
    return output, records, {formula: ' | '.join(sorted(items)) for formula, items in definitions.items()}
