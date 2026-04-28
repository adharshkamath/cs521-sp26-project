import enum


class Operation(enum.Enum):
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="
    EQ = "=="


class AtomicFormula:
    def __init__(self, var, op: Operation, value):
        self.var = var
        self.op = op
        self.value = value


class ConjunctiveLearner:
    def __init__(self):
        pass

    def generate_atomic_formulas(self, dataset):
        def generate_for_dpoint(data_point) -> list[AtomicFormula]:
            atomic_formulas = []
            for var in data_point:
                if var == "label":
                    continue
                value = data_point[var]
                for op in Operation:
                    atomic_formulas.append(AtomicFormula(var, op, value))
            return atomic_formulas

        formula_set = set()
        for data_point in dataset:
            atomic_formulas = generate_for_dpoint(data_point)
            for formula in atomic_formulas:
                formula_set.add((formula.var, formula.op, formula.value))
        return [AtomicFormula(*tup) for tup in formula_set]

    def test_atomic_formula(self, formula, dataset):
        pass

    def test_conjunction(self, formulas, dataset):
        pass

    def learn(self, dataset):
        atomic_formulas = self.generate_atomic_formulas(dataset)

        pass
