/**
 * Grow the dense bound arrays to cover varIndex, filling defaults
 * (offset 0, sign +1, range/upper Infinity, lower 0).
 */
/** Size the bound arrays for variable indices up to `varIndex` in one allocation. */
function ensureBoundCapacity(tableau, varIndex) {
    ensureCapacity(tableau, varIndex);
}
function ensureCapacity(tableau, varIndex) {
    const current = tableau.boundRange.length;
    if (varIndex < current)
        return;
    const size = Math.max(varIndex + 1, tableau.lastElementIndex + 1, current * 2, 16);
    const grow = (old, fill) => {
        const next = new Float64Array(size);
        next.set(old);
        if (fill !== 0)
            next.fill(fill, old.length);
        return next;
    };
    tableau.boundOffset = grow(tableau.boundOffset, 0);
    tableau.boundSign = grow(tableau.boundSign, 1);
    tableau.boundRange = grow(tableau.boundRange, Infinity);
    tableau.boundLower = grow(tableau.boundLower, 0);
    tableau.boundUpper = grow(tableau.boundUpper, Infinity);
}
/**
 * Substitute s = alpha + beta * s' for the variable at varIndex (beta = +/-1).
 * Updates the tableau rows and the variable's offset/sign.
 */
function substituteVariable(tableau, varIndex, alpha, beta) {
    const matrix = tableau.matrix;
    const width = tableau.width;
    const rhsColumn = tableau.rhsColumn;
    const row = tableau.rowByVarIndex[varIndex];
    if (row !== -1 && row !== undefined) {
        // basic: s = rhs - sum(a x)  =>  s' = (rhs - alpha) * beta - sum(beta a x)
        const rowOffset = row * width;
        matrix[rowOffset + rhsColumn] = (matrix[rowOffset + rhsColumn] - alpha) * beta;
        if (beta === -1) {
            for (let c = 1; c < width; c++) {
                matrix[rowOffset + c] = -matrix[rowOffset + c];
            }
        }
    }
    else {
        // nonbasic in column col: every row's rhs absorbs a * alpha
        const col = tableau.colByVarIndex[varIndex];
        const height = tableau.height;
        for (let r = 0; r < height; r++) {
            const idx = r * width + col;
            const a = matrix[idx];
            if (a !== 0) {
                matrix[r * width + rhsColumn] -= a * alpha;
                if (beta === -1)
                    matrix[idx] = -a;
            }
        }
    }
    ensureCapacity(tableau, varIndex);
    const sign = tableau.boundSign[varIndex];
    tableau.boundOffset[varIndex] += sign * alpha;
    tableau.boundSign[varIndex] = sign * beta;
}
/**
 * Set the actual bounds lb <= x <= ub of a variable (lb finite).
 *
 * A nonbasic variable resting at its upper bound stays there (so a
 * dual-feasible basis stays dual feasible); otherwise the variable is
 * re-anchored at its new lower bound.
 *
 * @returns False if the bounds are empty (lb > ub), which makes the node infeasible.
 */
function setVariableBounds(tableau, varIndex, lb, ub) {
    if (lb > ub + tableau.precision) {
        return false;
    }
    tableau.hasBounds = true;
    ensureCapacity(tableau, varIndex);
    const offset = tableau.boundOffset[varIndex];
    const sign = tableau.boundSign[varIndex];
    const isBasic = tableau.rowByVarIndex[varIndex] !== -1;
    let alpha;
    let beta;
    if (!isBasic && sign === -1 && ub !== Infinity) {
        // keep at upper bound: x = offset - s = ub - s'
        alpha = offset - ub;
        beta = 1;
    }
    else if (sign === 1) {
        // anchor at lower bound: x = offset + s = lb + s'
        alpha = lb - offset;
        beta = 1;
    }
    else {
        // complemented, re-anchor at lower bound: x = offset - s = lb + s'
        alpha = offset - lb;
        beta = -1;
    }
    if (alpha !== 0 || beta !== 1) {
        substituteVariable(tableau, varIndex, alpha, beta);
    }
    tableau.boundLower[varIndex] = lb;
    tableau.boundUpper[varIndex] = ub;
    tableau.boundRange[varIndex] = ub - lb;
    return true;
}
/** Current lower bound of a variable (0 unless changed). */
function lowerBoundOf(tableau, varIndex) {
    return varIndex < tableau.boundLower.length ? tableau.boundLower[varIndex] : 0;
}
/** Current upper bound of a variable (Infinity unless changed). */
function upperBoundOf(tableau, varIndex) {
    return varIndex < tableau.boundUpper.length ? tableau.boundUpper[varIndex] : Infinity;
}
/** Range (ub - lb) of the stored variable, Infinity when unbounded above. */
function rangeOf(tableau, varIndex) {
    const ranges = tableau.boundRange;
    return varIndex < ranges.length ? ranges[varIndex] : Infinity;
}
/** Actual value x of a variable given the current basis. */
function actualValue(tableau, varIndex) {
    const row = tableau.rowByVarIndex[varIndex];
    const stored = row !== -1 && row !== undefined
        ? tableau.matrix[row * tableau.width + tableau.rhsColumn]
        : 0;
    if (varIndex >= tableau.boundOffset.length)
        return stored;
    return tableau.boundOffset[varIndex] + tableau.boundSign[varIndex] * stored;
}
/** Actual value of a basic variable from its stored value. */
function toActual(tableau, varIndex, stored) {
    if (!tableau.hasBounds || varIndex >= tableau.boundOffset.length)
        return stored;
    return tableau.boundOffset[varIndex] + tableau.boundSign[varIndex] * stored;
}
/**
 * Complement the basic variable of a row that sits above its range, turning
 * the violation into an ordinary negative right-hand side.
 */
function flipRowToUpper(tableau, row) {
    const varIndex = tableau.varIndexByRow[row];
    substituteVariable(tableau, varIndex, rangeOf(tableau, varIndex), -1);
}
/**
 * Complement a nonbasic variable that moves to its upper bound (bound flip).
 */
function flipColumnToUpper(tableau, column) {
    const varIndex = tableau.varIndexByCol[column];
    substituteVariable(tableau, varIndex, rangeOf(tableau, varIndex), -1);
}
/** Capture the bound state (cheap when no bounds were ever set). */
function captureBounds(tableau, reuse = null) {
    if (!tableau.hasBounds)
        return null;
    const copy = (source, target) => {
        if (target !== undefined && target.length === source.length) {
            target.set(source);
            return target;
        }
        return source.slice();
    };
    return {
        hasBounds: true,
        offset: copy(tableau.boundOffset, reuse === null || reuse === void 0 ? void 0 : reuse.offset),
        sign: copy(tableau.boundSign, reuse === null || reuse === void 0 ? void 0 : reuse.sign),
        range: copy(tableau.boundRange, reuse === null || reuse === void 0 ? void 0 : reuse.range),
        lower: copy(tableau.boundLower, reuse === null || reuse === void 0 ? void 0 : reuse.lower),
        upper: copy(tableau.boundUpper, reuse === null || reuse === void 0 ? void 0 : reuse.upper),
    };
}
/** Restore a captured bound state (null resets to no bounds). */
function restoreBounds(tableau, state) {
    if (state === null) {
        if (tableau.hasBounds) {
            tableau.hasBounds = false;
            tableau.boundOffset = new Float64Array(0);
            tableau.boundSign = new Float64Array(0);
            tableau.boundRange = new Float64Array(0);
            tableau.boundLower = new Float64Array(0);
            tableau.boundUpper = new Float64Array(0);
        }
        return;
    }
    tableau.hasBounds = true;
    // Copy into the live arrays when sizes match (no allocation per node).
    const copy = (source, target) => {
        if (target.length === source.length) {
            target.set(source);
            return target;
        }
        return source.slice();
    };
    tableau.boundOffset = copy(state.offset, tableau.boundOffset);
    tableau.boundSign = copy(state.sign, tableau.boundSign);
    tableau.boundRange = copy(state.range, tableau.boundRange);
    tableau.boundLower = copy(state.lower, tableau.boundLower);
    tableau.boundUpper = copy(state.upper, tableau.boundUpper);
}

/**
 * @file src/tableau/solution.ts
 * @description Solution classes for LP and MIP results
 *
 * Provides solution containers for optimization results:
 * - Solution: Base class for continuous LP problems
 * - MilpSolution: Extended class for mixed-integer problems
 *
 * Solutions include feasibility status, objective value, and variable values.
 */
/**
 * Represents a solution to a linear programming problem.
 *
 * Contains the feasibility status, objective value, and provides a method
 * to extract variable values from the tableau's current state.
 */
class Solution {
    /**
     * @param tableau - The solved tableau containing variable values.
     * @param evaluation - Objective value (already sign-corrected for min/max).
     * @param feasible - Whether a feasible solution exists.
     * @param bounded - Whether the objective is bounded.
     */
    constructor(tableau, evaluation, feasible, bounded) {
        this.feasible = feasible;
        this.evaluation = evaluation;
        this.bounded = bounded;
        this._tableau = tableau;
        this.solutionSet = {};
    }
    /**
     * Extract variable values from the tableau's current state.
     *
     * Iterates over all basic variables, skipping slack variables, and
     * rounds values to the tableau's precision to avoid floating-point noise.
     *
     * @returns A map from variable ID to its solution value.
     */
    generateSolutionSet() {
        const solutionSet = {};
        const tableau = this._tableau;
        const varIndexByRow = tableau.varIndexByRow;
        const variablesPerIndex = tableau.variablesPerIndex;
        const matrix = tableau.matrix;
        const width = tableau.width;
        const rhsColumn = tableau.rhsColumn;
        const lastRow = tableau.height - 1;
        const roundingCoeff = Math.round(1 / tableau.precision);
        for (let r = 1; r <= lastRow; r += 1) {
            const varIndex = varIndexByRow[r];
            const variable = variablesPerIndex[varIndex];
            if (variable === undefined || variable.isSlack === true) {
                continue;
            }
            const varValue = toActual(tableau, varIndex, matrix[r * width + rhsColumn]);
            solutionSet[variable.id] =
                Math.round((Number.EPSILON + varValue) * roundingCoeff) / roundingCoeff;
        }
        // With column bounds a nonbasic variable rests at a bound that may be nonzero.
        if (tableau.hasBounds) {
            const variables = tableau.variables;
            for (let v = 0; v < variables.length; v++) {
                const variable = variables[v];
                if (variable.isSlack === true || tableau.rowByVarIndex[variable.index] !== -1) {
                    continue;
                }
                const value = actualValue(tableau, variable.index);
                if (value !== 0) {
                    solutionSet[variable.id] =
                        Math.round((Number.EPSILON + value) * roundingCoeff) / roundingCoeff;
                }
            }
        }
        return solutionSet;
    }
}
/**
 * Represents a solution to a mixed-integer programming problem.
 *
 * Extends the base Solution with the number of branch-and-cut iterations
 * performed, which is useful for performance analysis and debugging.
 */
class MilpSolution extends Solution {
    /**
     * @param tableau - The solved tableau.
     * @param evaluation - Objective value.
     * @param feasible - Whether an integer-feasible solution was found.
     * @param bounded - Whether the problem is bounded.
     * @param branchAndCutIterations - Number of B&C nodes explored.
     */
    constructor(tableau, evaluation, feasible, bounded, branchAndCutIterations) {
        super(tableau, evaluation, feasible, bounded);
        this.iter = branchAndCutIterations;
    }
}

/**
 * Binary min-heap for branch-and-bound node selection.
 *
 * Orders branches by relaxed objective value (lowest first), with LIFO
 * tie-breaking so that more recently created nodes are explored first
 * when evaluations are equal. This mimics depth-first behavior in ties.
 *
 * Uses a flat array for cache efficiency and an object pool to reduce
 * garbage collection pressure during intensive B&B traversals.
 */
class BranchMinHeap {
    /**
     * @param initialCapacity - Pre-allocated array size (grows automatically if exceeded).
     */
    constructor(initialCapacity = 64) {
        this.heap = new Array(initialCapacity);
        this.size = 0;
        this.seqCounter = 0;
        this.pool = new Array(64);
        this.poolSize = 0;
    }
    /** Allocate a HeapEntry, reusing from the pool if available. */
    allocEntry(branch, seq) {
        if (this.poolSize > 0) {
            const entry = this.pool[--this.poolSize];
            entry.branch = branch;
            entry.seq = seq;
            return entry;
        }
        return { branch, seq };
    }
    /** Return a HeapEntry to the pool for reuse (capped at 256 entries). */
    freeEntry(entry) {
        if (this.poolSize < 256) {
            this.pool[this.poolSize++] = entry;
        }
    }
    /** Number of branches currently in the heap. */
    get length() {
        return this.size;
    }
    /** Whether the heap contains no branches. */
    isEmpty() {
        return this.size === 0;
    }
    /** Remove all entries and reset the sequence counter. */
    clear() {
        this.size = 0;
        this.seqCounter = 0;
    }
    /**
     * Compare two entries for priority ordering.
     * @returns True if `a` should be extracted before `b`.
     */
    isBefore(a, b) {
        if (a.branch.relaxedEvaluation !== b.branch.relaxedEvaluation) {
            return a.branch.relaxedEvaluation < b.branch.relaxedEvaluation;
        }
        // LIFO tie-breaking: higher seq (more recent) comes first
        return a.seq > b.seq;
    }
    /**
     * Insert a branch into the heap. O(log n).
     * @param branch - The B&B node to insert.
     */
    push(branch) {
        const heap = this.heap;
        let idx = this.size;
        this.size++;
        // Grow if needed
        if (idx >= heap.length) {
            heap.length = heap.length * 2;
        }
        const entry = this.allocEntry(branch, this.seqCounter++);
        // Bubble up
        while (idx > 0) {
            const parentIdx = (idx - 1) >> 1;
            const parent = heap[parentIdx];
            if (!this.isBefore(entry, parent)) {
                break;
            }
            heap[idx] = parent;
            idx = parentIdx;
        }
        heap[idx] = entry;
    }
    /**
     * Remove and return the highest-priority branch (lowest relaxed evaluation). O(log n).
     * @returns The most promising branch, or undefined if empty.
     */
    pop() {
        if (this.size === 0) {
            return undefined;
        }
        const heap = this.heap;
        const poppedEntry = heap[0];
        const result = poppedEntry.branch;
        this.size--;
        // Return entry to pool
        this.freeEntry(poppedEntry);
        if (this.size === 0) {
            return result;
        }
        // Move last element to root and bubble down
        const last = heap[this.size];
        let idx = 0;
        const halfSize = this.size >> 1;
        while (idx < halfSize) {
            let childIdx = (idx << 1) + 1;
            let child = heap[childIdx];
            const rightIdx = childIdx + 1;
            if (rightIdx < this.size && this.isBefore(heap[rightIdx], child)) {
                childIdx = rightIdx;
                child = heap[rightIdx];
            }
            if (!this.isBefore(child, last)) {
                break;
            }
            heap[idx] = child;
            idx = childIdx;
        }
        heap[idx] = last;
        return result;
    }
    /**
     * View the highest-priority branch without removing it. O(1).
     * @returns The most promising branch, or undefined if empty.
     */
    peek() {
        return this.size > 0 ? this.heap[0].branch : undefined;
    }
}

/**
 * @file src/tableau/pseudocosts.ts
 * @description Pseudocosts for branching-variable selection
 *
 * A pseudocost is the average objective degradation per unit of change when
 * a variable is branched on in one direction (Bénichou et al. 1971). Branching
 * on x = 2.3 down moves it by f = 0.3 and up by 1 - f = 0.7; if the child's
 * LP bound worsens by g, the observation is g / f (down) or g / (1 - f) (up).
 *
 * Candidates are scored with the product rule (Achterberg 2007, ch. 5):
 * max(down gain, eps) * max(up gain, eps), which prefers variables that
 * degrade both children over ones that degrade only one.
 */
/** Observations per direction before a pseudocost is trusted (SCIP's default η_rel is 8). */
const RELIABILITY = 4;
const SCORE_EPS = 1e-6;
class Pseudocosts {
    constructor(nVars) {
        this.totalUp = 0;
        this.totalUpCount = 0;
        this.totalDown = 0;
        this.totalDownCount = 0;
        this.upSum = new Float64Array(nVars);
        this.upCount = new Int32Array(nVars);
        this.downSum = new Float64Array(nVars);
        this.downCount = new Int32Array(nVars);
    }
    /**
     * Record one branching observation.
     * @param distance - How far the branch moved the variable (f down, 1 - f up).
     * @param gain - Child bound minus parent bound (>= 0 in the minimization form).
     */
    record(varIndex, up, distance, gain) {
        if (!(distance > 1e-9) || !Number.isFinite(gain))
            return;
        const perUnit = Math.max(0, gain) / distance;
        if (up) {
            this.upSum[varIndex] += perUnit;
            this.upCount[varIndex]++;
            this.totalUp += perUnit;
            this.totalUpCount++;
        }
        else {
            this.downSum[varIndex] += perUnit;
            this.downCount[varIndex]++;
            this.totalDown += perUnit;
            this.totalDownCount++;
        }
    }
    /** Fewer observations of the two directions. */
    reliability(varIndex) {
        return Math.min(this.upCount[varIndex], this.downCount[varIndex]);
    }
    /** Per-unit up pseudocost; the average over all variables if none observed yet. */
    up(varIndex) {
        const n = this.upCount[varIndex];
        if (n > 0)
            return this.upSum[varIndex] / n;
        return this.totalUpCount > 0 ? this.totalUp / this.totalUpCount : 1;
    }
    /** Per-unit down pseudocost; the average over all variables if none observed yet. */
    down(varIndex) {
        const n = this.downCount[varIndex];
        if (n > 0)
            return this.downSum[varIndex] / n;
        return this.totalDownCount > 0 ? this.totalDown / this.totalDownCount : 1;
    }
    /** Product-rule score of branching on a variable with fractional part f. */
    score(varIndex, f) {
        return productScore(this.down(varIndex) * f, this.up(varIndex) * (1 - f));
    }
}
/** Product rule over the two children's (estimated or measured) gains. */
function productScore(downGain, upGain) {
    return Math.max(downGain, SCORE_EPS) * Math.max(upGain, SCORE_EPS);
}

/**
 * A continuous decision variable in the optimization problem.
 *
 * Variables represent quantities the solver can adjust. Each variable has
 * an objective coefficient (`cost`), a solution `value`, and a `priority`
 * level for hierarchical optimization.
 */
class Variable {
    /**
     * @param id - Unique identifier for this variable.
     * @param cost - Objective function coefficient.
     * @param index - Internal tableau index.
     * @param priority - Priority level for hierarchical optimization.
     */
    constructor(id, cost, index, priority) {
        this.id = id;
        this.cost = cost;
        this.index = index;
        this.value = 0;
        this.priority = priority;
    }
}
/**
 * A decision variable restricted to integer values.
 * The branch-and-cut algorithm ensures integrality in the final solution.
 */
class IntegerVariable extends Variable {
    constructor(id, cost, index, priority) {
        super(id, cost, index, priority);
        this.isInteger = true;
    }
}
/**
 * An internal variable added to convert inequality constraints to equalities.
 * Slack variables have zero cost and priority and are excluded from solution output.
 */
class SlackVariable extends Variable {
    /**
     * @param id - Identifier (typically "s" + index).
     * @param index - Internal tableau index.
     */
    constructor(id, index) {
        super(id, 0, index, 0);
        this.isSlack = true;
    }
}
/**
 * A single term in a linear expression: a variable multiplied by a coefficient.
 */
class Term {
    constructor(variable, coefficient) {
        this.variable = variable;
        this.coefficient = coefficient;
    }
}
/**
 * Create a relaxation variable for a soft constraint.
 *
 * Relaxation variables allow constraints to be violated at a cost in the objective.
 * The `weight` controls how expensive violation is; `priority` controls hierarchical ordering.
 *
 * @param model - The model to add the relaxation variable to.
 * @param weight - Cost per unit of constraint violation (default: 1).
 * @param priority - Priority level; "required" (or 0) means no relaxation is created.
 * @returns The relaxation variable, or null if priority is "required".
 */
function createRelaxationVariable(model, weight, priority) {
    if (priority === 0 || priority === "required") {
        return null;
    }
    const normalizedWeight = weight === undefined ? 1 : weight;
    const normalizedPriority = priority === undefined ? 1 : priority;
    const actualWeight = model.isMinimization === false ? -normalizedWeight : normalizedWeight;
    return model.addVariable(actualWeight, "r" + model.relaxationIndex++, false, false, normalizedPriority);
}
/**
 * A linear inequality constraint: sum(terms) <= rhs (upper bound) or sum(terms) >= rhs (lower bound).
 *
 * Constraints are created via `model.smallerThan()` or `model.greaterThan()` and populated
 * with terms via the fluent `addTerm()` method. Internally, the constraint is stored
 * in standard form with a slack variable.
 *
 * @example
 * ```ts
 * // x + 2y <= 10
 * const c = model.smallerThan(10);
 * c.addTerm(1, x).addTerm(2, y);
 * ```
 */
class Constraint {
    /**
     * @param rhs - Right-hand side value.
     * @param isUpperBound - True for <= constraint, false for >=.
     * @param index - Internal index assigned by the tableau.
     * @param model - Parent model for registering coefficient updates.
     */
    constructor(rhs, isUpperBound, index, model) {
        this.slack = new SlackVariable("s" + index, index);
        this.index = index;
        this.model = model;
        this.rhs = rhs;
        this.isUpperBound = isUpperBound;
        this.terms = [];
        this.termsByVarIndex = {};
        this.relaxation = null;
    }
    /**
     * Add a term (coefficient * variable) to this constraint.
     * If the variable already has a term, the coefficients are summed.
     *
     * @param coefficient - Scalar multiplier for the variable.
     * @param variable - The decision variable.
     * @returns This constraint for method chaining.
     */
    addTerm(coefficient, variable) {
        const varIndex = variable.index;
        const term = this.termsByVarIndex[varIndex];
        if (term === undefined) {
            // No term for given variable
            const newTerm = new Term(variable, coefficient);
            this.termsByVarIndex[varIndex] = newTerm;
            this.terms.push(newTerm);
            const signedCoefficient = this.isUpperBound === true ? -coefficient : coefficient;
            this.model.updateConstraintCoefficient(this, variable, signedCoefficient);
        }
        else {
            // Term for given variable already exists
            // updating its coefficient
            const newCoefficient = term.coefficient + coefficient;
            this.setVariableCoefficient(newCoefficient, variable);
        }
        return this;
    }
    /** @deprecated Not yet implemented. Placeholder for future term removal. */
    removeTerm(_term) {
        return this;
    }
    /**
     * Update the right-hand side value of this constraint.
     * Propagates the change to the tableau if already initialized.
     *
     * @param newRhs - New RHS value.
     * @returns This constraint for method chaining.
     */
    setRightHandSide(newRhs) {
        if (newRhs !== this.rhs) {
            let difference = newRhs - this.rhs;
            if (this.isUpperBound === true) {
                difference = -difference;
            }
            this.rhs = newRhs;
            this.model.updateRightHandSide(this, difference);
        }
        return this;
    }
    /**
     * Set the coefficient of a variable in this constraint.
     * Creates a new term if the variable doesn't already appear.
     *
     * @param newCoefficient - The new coefficient value.
     * @param variable - The variable whose coefficient to set.
     * @returns This constraint for chaining, or void if the variable has no index.
     */
    setVariableCoefficient(newCoefficient, variable) {
        const varIndex = variable.index;
        if (varIndex === -1) {
            // eslint-disable-next-line no-console
            console.warn("[Constraint.setVariableCoefficient] Trying to change coefficient of inexistant variable.");
            return;
        }
        const term = this.termsByVarIndex[varIndex];
        if (term === undefined) {
            // No term for given variable
            this.addTerm(newCoefficient, variable);
        }
        else if (newCoefficient !== term.coefficient) {
            // Term for given variable already exists
            // updating its coefficient if changed
            let difference = newCoefficient - term.coefficient;
            if (this.isUpperBound === true) {
                difference = -difference;
            }
            term.coefficient = newCoefficient;
            this.model.updateConstraintCoefficient(this, variable, difference);
        }
        return this;
    }
    /**
     * Make this constraint "soft" by adding a relaxation variable.
     * Violation of the constraint incurs a penalty in the objective.
     *
     * @param weight - Cost per unit of violation (default: 1).
     * @param priority - Priority level for hierarchical optimization.
     */
    relax(weight, priority) {
        this.relaxation = createRelaxationVariable(this.model, weight, priority);
        this._relax(this.relaxation);
    }
    /**
     * Apply a relaxation variable to this constraint.
     * Adds the variable with coefficient +1 (lower bound) or -1 (upper bound).
     */
    _relax(relaxationVariable) {
        if (relaxationVariable === null) {
            // Relaxation variable not created, priority was probably "required"
            return;
        }
        if (this.isUpperBound) {
            this.setVariableCoefficient(-1, relaxationVariable);
        }
        else {
            this.setVariableCoefficient(1, relaxationVariable);
        }
    }
}
/**
 * An equality constraint represented as two paired inequalities (upper + lower bound).
 *
 * Created via `model.equal(rhs)`. Operations like `addTerm()` and `relax()` are
 * delegated to both underlying constraints simultaneously.
 */
class Equality {
    constructor(constraintUpper, constraintLower) {
        /** Type discriminator for distinguishing Equality from Constraint. */
        this.isEquality = true;
        this.upperBound = constraintUpper;
        this.lowerBound = constraintLower;
        this.model = constraintUpper.model;
        this.rhs = constraintUpper.rhs;
        this.relaxation = null;
    }
    /**
     * Add a term to both sides of the equality.
     * @param coefficient - Scalar multiplier.
     * @param variable - The decision variable.
     * @returns This equality for method chaining.
     */
    addTerm(coefficient, variable) {
        this.upperBound.addTerm(coefficient, variable);
        this.lowerBound.addTerm(coefficient, variable);
        return this;
    }
    /** @deprecated Not yet implemented. Placeholder for future term removal. */
    removeTerm(_term) {
        this.upperBound.removeTerm(_term);
        this.lowerBound.removeTerm(_term);
        return this;
    }
    /**
     * Update the RHS value for both inequality constraints.
     * @param rhs - New right-hand side value.
     */
    setRightHandSide(rhs) {
        this.upperBound.setRightHandSide(rhs);
        this.lowerBound.setRightHandSide(rhs);
        this.rhs = rhs;
    }
    /**
     * Make this equality constraint soft by adding a shared relaxation variable to both bounds.
     * @param weight - Cost per unit of violation.
     * @param priority - Priority level for hierarchical optimization.
     */
    relax(weight, priority) {
        this.relaxation = createRelaxationVariable(this.model, weight, priority);
        this.upperBound.relaxation = this.relaxation;
        this.upperBound._relax(this.relaxation);
        this.lowerBound.relaxation = this.relaxation;
        this.lowerBound._relax(this.relaxation);
    }
}
/**
 * A wrapped numeric constant, used for expression building APIs.
 */
class Numeral {
    constructor(value) {
        this.value = value;
    }
}

/**
 * @file src/tableau/kernel.ts
 * @description WebAssembly SIMD kernel for the dense pivot row update
 *
 * The pivot's rank-1 update (row -= coefficient * pivotRow for every row) is
 * most of the solver's runtime. V8 does not vectorize the JS loop; the same
 * loop in WebAssembly with f64x2 runs 3-5x faster and gives bit-identical
 * results (a multiply and a subtract per entry, no fused multiply-add).
 *
 * WebAssembly can only touch its own memory, so a matrix that wants the
 * kernel is allocated inside a WebAssembly.Memory by allocMatrix, followed by
 * scratch space for the dense pivot row. Any other matrix, and any runtime
 * without WebAssembly SIMD, uses the JS update in simplex.ts.
 *
 * The module below is assembled from this text (wabt, simd enabled):
 *
 *     (module
 *       (memory (import "e" "mem") 1)
 *       ;; normalize(row, w, quot, p): divide the pivot row (byte offset row, w entries) by quot,
 *       ;; zero entries that are or become noise (|x| <= 1e-16), store the result in the matrix
 *       ;; and in the dense scratch row at p. Returns the number of entries kept.
 *       (func (export "normalize") (param $row i32) (param $w i32) (param $quot f64) (param $p i32) (result i32)
 *         (local $c i32) (local $end i32) (local $end2 i32) (local $n i32) (local $v v128) (local $x v128) (local $keep v128) (local $q v128) (local $eps v128) (local $s f64) (local $t f64)
 *         (local.set $q (f64x2.splat (local.get $quot)))
 *         (local.set $eps (f64x2.splat (f64.const 1e-16)))
 *         (local.set $c (local.get $row))
 *         (local.set $end (i32.add (local.get $row) (i32.shl (local.get $w) (i32.const 3))))
 *         (local.set $end2 (i32.sub (local.get $end) (i32.const 15)))
 *         (block $d (loop $l
 *           (br_if $d (i32.ge_u (local.get $c) (local.get $end2)))
 *           (local.set $v (v128.load (local.get $c)))
 *           (local.set $x (f64x2.div (local.get $v) (local.get $q)))
 *           (local.set $keep (v128.not (v128.or
 *             (f64x2.le (f64x2.abs (local.get $x)) (local.get $eps))
 *             (f64x2.le (f64x2.abs (local.get $v)) (local.get $eps)))))
 *           (local.set $x (v128.and (local.get $x) (local.get $keep)))
 *           (v128.store (local.get $c) (local.get $x))
 *           (v128.store (local.get $p) (local.get $x))
 *           (local.set $n (i32.add (local.get $n) (i32.popcnt (i64x2.bitmask (local.get $keep)))))
 *           (local.set $c (i32.add (local.get $c) (i32.const 16)))
 *           (local.set $p (i32.add (local.get $p) (i32.const 16)))
 *           (br $l)))
 *         (if (i32.lt_u (local.get $c) (local.get $end)) (then
 *           (local.set $s (f64.load (local.get $c)))
 *           (local.set $t (f64.div (local.get $s) (local.get $quot)))
 *           (if (i32.or
 *                 (f64.le (f64.abs (local.get $t)) (f64.const 1e-16))
 *                 (f64.le (f64.abs (local.get $s)) (f64.const 1e-16)))
 *             (then (local.set $t (f64.const 0)))
 *             (else (local.set $n (i32.add (local.get $n) (i32.const 1)))))
 *           (f64.store (local.get $c) (local.get $t))
 *           (f64.store (local.get $p) (local.get $t))))
 *         (local.get $n))
 *       (func (export "update") (param $p i32) (param $w i32) (param $h i32) (param $pr i32) (param $pc i32) (param $quot f64)
 *         (local $r i32) (local $row i32) (local $c i32) (local $end i32) (local $end2 i32) (local $end4 i32) (local $coef f64) (local $v v128) (local $q i32) (local $pcaddr i32)
 *         (block $done (loop $rows
 *           (br_if $done (i32.ge_u (local.get $r) (local.get $h)))
 *           (if (i32.ne (local.get $r) (local.get $pr)) (then
 *             (local.set $row (i32.shl (i32.mul (local.get $r) (local.get $w)) (i32.const 3)))
 *             (local.set $pcaddr (i32.add (local.get $row) (i32.shl (local.get $pc) (i32.const 3))))
 *             (local.set $coef (f64.load (local.get $pcaddr)))
 *             (if (i32.eqz (f64.le (f64.abs (local.get $coef)) (f64.const 1e-16))) (then
 *               (local.set $v (f64x2.splat (local.get $coef)))
 *               (local.set $c (local.get $row))
 *               (local.set $q (local.get $p))
 *               (local.set $end (i32.add (local.get $row) (i32.shl (local.get $w) (i32.const 3))))
 *               (local.set $end2 (i32.sub (local.get $end) (i32.const 15)))
 *               (local.set $end4 (i32.sub (local.get $end) (i32.const 63)))
 *               (block $d4 (loop $l4
 *                 (br_if $d4 (i32.ge_u (local.get $c) (local.get $end4)))
 *                 (v128.store offset=0 (local.get $c) (f64x2.sub (v128.load offset=0 (local.get $c)) (f64x2.mul (local.get $v) (v128.load offset=0 (local.get $q)))))
 *                 (v128.store offset=16 (local.get $c) (f64x2.sub (v128.load offset=16 (local.get $c)) (f64x2.mul (local.get $v) (v128.load offset=16 (local.get $q)))))
 *                 (v128.store offset=32 (local.get $c) (f64x2.sub (v128.load offset=32 (local.get $c)) (f64x2.mul (local.get $v) (v128.load offset=32 (local.get $q)))))
 *                 (v128.store offset=48 (local.get $c) (f64x2.sub (v128.load offset=48 (local.get $c)) (f64x2.mul (local.get $v) (v128.load offset=48 (local.get $q)))))
 *                 (local.set $c (i32.add (local.get $c) (i32.const 64)))
 *                 (local.set $q (i32.add (local.get $q) (i32.const 64)))
 *                 (br $l4)))
 *               (block $d2 (loop $l2
 *                 (br_if $d2 (i32.ge_u (local.get $c) (local.get $end2)))
 *                 (v128.store (local.get $c) (f64x2.sub (v128.load (local.get $c)) (f64x2.mul (local.get $v) (v128.load (local.get $q)))))
 *                 (local.set $c (i32.add (local.get $c) (i32.const 16)))
 *                 (local.set $q (i32.add (local.get $q) (i32.const 16)))
 *                 (br $l2)))
 *               (if (i32.lt_u (local.get $c) (local.get $end)) (then
 *                 (f64.store (local.get $c) (f64.sub (f64.load (local.get $c)) (f64.mul (local.get $coef) (f64.load (local.get $q)))))))
 *               (f64.store (local.get $pcaddr) (f64.div (f64.neg (local.get $coef)) (local.get $quot)))
 *             ))
 *           ))
 *           (local.set $r (i32.add (local.get $r) (i32.const 1)))
 *           (br $rows)))
 *       )
 *     )
 */
// prettier-ignore
const KERNEL_MODULE = new Uint8Array([
    0, 97, 115, 109, 1, 0, 0, 0, 1, 18, 2, 96, 4, 127, 127, 124, 127, 1, 127, 96,
    6, 127, 127, 127, 127, 127, 124, 0, 2, 10, 1, 1, 101, 3, 109, 101, 109, 2, 0, 1,
    3, 3, 2, 0, 1, 7, 22, 2, 9, 110, 111, 114, 109, 97, 108, 105, 122, 101, 0, 0,
    6, 117, 112, 100, 97, 116, 101, 0, 1, 10, 211, 4, 2, 240, 1, 3, 4, 127, 5, 123,
    2, 124, 32, 2, 253, 20, 33, 11, 68, 188, 137, 216, 151, 178, 210, 156, 60, 253, 20, 33,
    12, 32, 0, 33, 4, 32, 0, 32, 1, 65, 3, 116, 106, 33, 5, 32, 5, 65, 15, 107,
    33, 6, 2, 64, 3, 64, 32, 4, 32, 6, 79, 13, 1, 32, 4, 253, 0, 4, 0, 33,
    8, 32, 8, 32, 11, 253, 243, 1, 33, 9, 32, 9, 253, 236, 1, 32, 12, 253, 75, 32,
    8, 253, 236, 1, 32, 12, 253, 75, 253, 80, 253, 77, 33, 10, 32, 9, 32, 10, 253, 78,
    33, 9, 32, 4, 32, 9, 253, 11, 4, 0, 32, 3, 32, 9, 253, 11, 4, 0, 32, 7,
    32, 10, 253, 196, 1, 105, 106, 33, 7, 32, 4, 65, 16, 106, 33, 4, 32, 3, 65, 16,
    106, 33, 3, 12, 0, 11, 11, 32, 4, 32, 5, 73, 4, 64, 32, 4, 43, 3, 0, 33,
    13, 32, 13, 32, 2, 163, 33, 14, 32, 14, 153, 68, 188, 137, 216, 151, 178, 210, 156, 60,
    101, 32, 13, 153, 68, 188, 137, 216, 151, 178, 210, 156, 60, 101, 114, 4, 64, 68, 0, 0,
    0, 0, 0, 0, 0, 0, 33, 14, 5, 32, 7, 65, 1, 106, 33, 7, 11, 32, 4, 32,
    14, 57, 3, 0, 32, 3, 32, 14, 57, 3, 0, 11, 32, 7, 11, 222, 2, 4, 6, 127,
    1, 124, 1, 123, 2, 127, 2, 64, 3, 64, 32, 6, 32, 2, 79, 13, 1, 32, 6, 32,
    3, 71, 4, 64, 32, 6, 32, 1, 108, 65, 3, 116, 33, 7, 32, 7, 32, 4, 65, 3,
    116, 106, 33, 15, 32, 15, 43, 3, 0, 33, 12, 32, 12, 153, 68, 188, 137, 216, 151, 178,
    210, 156, 60, 101, 69, 4, 64, 32, 12, 253, 20, 33, 13, 32, 7, 33, 8, 32, 0, 33,
    14, 32, 7, 32, 1, 65, 3, 116, 106, 33, 9, 32, 9, 65, 15, 107, 33, 10, 32, 9,
    65, 63, 107, 33, 11, 2, 64, 3, 64, 32, 8, 32, 11, 79, 13, 1, 32, 8, 32, 8,
    253, 0, 4, 0, 32, 13, 32, 14, 253, 0, 4, 0, 253, 242, 1, 253, 241, 1, 253, 11,
    4, 0, 32, 8, 32, 8, 253, 0, 4, 16, 32, 13, 32, 14, 253, 0, 4, 16, 253, 242,
    1, 253, 241, 1, 253, 11, 4, 16, 32, 8, 32, 8, 253, 0, 4, 32, 32, 13, 32, 14,
    253, 0, 4, 32, 253, 242, 1, 253, 241, 1, 253, 11, 4, 32, 32, 8, 32, 8, 253, 0,
    4, 48, 32, 13, 32, 14, 253, 0, 4, 48, 253, 242, 1, 253, 241, 1, 253, 11, 4, 48,
    32, 8, 65, 192, 0, 106, 33, 8, 32, 14, 65, 192, 0, 106, 33, 14, 12, 0, 11, 11,
    2, 64, 3, 64, 32, 8, 32, 10, 79, 13, 1, 32, 8, 32, 8, 253, 0, 4, 0, 32,
    13, 32, 14, 253, 0, 4, 0, 253, 242, 1, 253, 241, 1, 253, 11, 4, 0, 32, 8, 65,
    16, 106, 33, 8, 32, 14, 65, 16, 106, 33, 14, 12, 0, 11, 11, 32, 8, 32, 9, 73,
    4, 64, 32, 8, 32, 8, 43, 3, 0, 32, 12, 32, 14, 43, 3, 0, 162, 161, 57, 3,
    0, 11, 32, 15, 32, 12, 154, 32, 5, 163, 57, 3, 0, 11, 11, 32, 6, 65, 1, 106,
    33, 6, 12, 0, 11, 11, 11,
]);
/** Matrices below this many cells stay plain arrays (setup would cost more than it saves). */
const MIN_CELLS = 2048;
const PAGE_BYTES = 65536;
let wasmModule;
const kernels = new WeakMap();
function kernelDisabled() {
    var _a;
    const env = (_a = globalThis.process) === null || _a === void 0 ? void 0 : _a.env;
    return (env === null || env === void 0 ? void 0 : env.JSLP_NO_WASM) === "1";
}
function getApi() {
    const api = globalThis.WebAssembly;
    return api === undefined || kernelDisabled() ? null : api;
}
/**
 * Allocate a zeroed matrix of `cells` doubles. When the kernel is available
 * the matrix lives in WebAssembly memory with room for a pivot row of
 * `width` entries after it; otherwise this is a plain Float64Array.
 */
function allocMatrix(cells, width) {
    const api = cells >= MIN_CELLS ? getApi() : null;
    if (api === null)
        return new Float64Array(cells);
    try {
        if (wasmModule === undefined)
            wasmModule = new api.Module(KERNEL_MODULE);
        if (wasmModule === null)
            return new Float64Array(cells);
        const scratch = Math.max(width, 16) * 2;
        const bytes = (cells + scratch) * 8;
        const memory = new api.Memory({ initial: Math.ceil(bytes / PAGE_BYTES) });
        const instance = new api.Instance(wasmModule, { e: { mem: memory } });
        const matrix = new Float64Array(memory.buffer, 0, cells);
        kernels.set(matrix, {
            update: instance.exports.update,
            normalize: instance.exports.normalize,
            pivotRow: new Float64Array(memory.buffer, cells * 8, scratch),
            pivotRowOffset: cells * 8,
        });
        return matrix;
    }
    catch {
        // No SIMD, or WebAssembly compilation is forbidden (CSP).
        wasmModule = null;
        return new Float64Array(cells);
    }
}
/** The kernel for a matrix from allocMatrix, if it has one. */
function kernelOf(matrix) {
    return kernels.get(matrix);
}

/** Cuts rejected for their coefficient range since the last takeRangeRejections(). */
let rangeRejections = 0;
/**
 * Number of Gomory cuts rejected for coefficient range since the last call.
 * Non-zero means relaxNoise would produce cuts the plain pass did not.
 */
function takeRangeRejections() {
    const count = rangeRejections;
    rangeRejections = 0;
    return count;
}
/** Slack indices created for cut rows, per tableau (only those rows may be removed). */
const cutSlacks = new WeakMap();
/** Rows whose basic value is this close to an integer are not cut. */
const MIN_FRACTION$1 = 0.005;
/** Cuts whose largest/smallest coefficient ratio exceeds this are numerically unsafe. */
const MAX_DYNAMISM = 1e6;
/** Cut coefficients below this (the cut reads "... >= 1") are noise and are relaxed away. */
const TINY = 1e-9;
/** A cut whose right-hand side gave up more than this to relaxed coefficients is dropped. */
const MAX_RELAXATION = 1e-3;
/** Coefficients below this are treated as zero when reading the row. */
const ZERO = 1e-11;
/**
 * Append up to `maxCuts` GMI cuts, from the most fractional integer rows, as
 * new tableau rows whose slack is basic and negative (violated). The basis
 * stays dual feasible, so phase 1 re-optimizes with a few dual pivots.
 *
 * @param relaxNoise - Relax noise-sized coefficients out of a cut instead of
 *   rejecting the cut for its coefficient range. Yields many more cuts.
 * @returns The number of cuts added.
 */
function addGomoryCuts(tableau, maxCuts, relaxNoise = false) {
    const model = tableau.model;
    if (!model || maxCuts <= 0)
        return 0;
    const width = tableau.width;
    const lastColumn = width - 1;
    const precision = tableau.precision;
    const variablesPerIndex = tableau.variablesPerIndex;
    const varIndexByCol = tableau.varIndexByCol;
    const unrestrictedVars = tableau.unrestrictedVars;
    // Which columns hold an integer variable (stored integral) or a fixed one.
    const columnKind = new Int8Array(width); // 0 continuous, 1 integer, 2 fixed
    for (let c = 1; c <= lastColumn; c++) {
        const v = varIndexByCol[c];
        if (rangeOf(tableau, v) <= precision) {
            columnKind[c] = 2;
            continue;
        }
        const variable = variablesPerIndex[v];
        const offset = v < tableau.boundOffset.length ? tableau.boundOffset[v] : 0;
        if ((variable === null || variable === void 0 ? void 0 : variable.isInteger) === true && Number.isInteger(offset))
            columnKind[c] = 1;
    }
    // Candidate rows: integer basic variables with a fractional value.
    const rows = [];
    const score = [];
    const integerVariables = model.integerVariables;
    for (let i = 0; i < integerVariables.length; i++) {
        const v = integerVariables[i].index;
        const row = tableau.rowByVarIndex[v];
        if (row === -1 || row === undefined)
            continue;
        const offset = v < tableau.boundOffset.length ? tableau.boundOffset[v] : 0;
        if (!Number.isInteger(offset))
            continue;
        const value = tableau.matrix[row * width];
        const f0 = value - Math.floor(value);
        if (f0 < MIN_FRACTION$1 || f0 > 1 - MIN_FRACTION$1)
            continue;
        rows.push(row);
        score.push(Math.min(f0, 1 - f0));
    }
    const order = rows.map((_, i) => i).sort((i, j) => score[j] - score[i] || rows[i] - rows[j]);
    const cut = new Float64Array(width);
    let added = 0;
    for (let k = 0; k < order.length && added < maxCuts; k++) {
        const row = rows[order[k]];
        const matrix = tableau.matrix;
        const rowOffset = row * width;
        const b = matrix[rowOffset];
        const f0 = b - Math.floor(b);
        let valid = true;
        let largest = 0;
        let smallest = Infinity;
        let relaxed = 0;
        for (let c = 1; c <= lastColumn; c++) {
            cut[c] = 0;
            const a = matrix[rowOffset + c];
            if (a > -ZERO && a < ZERO)
                continue;
            const kind = columnKind[c];
            if (kind === 2)
                continue; // fixed at zero: contributes nothing
            if (unrestrictedVars[varIndexByCol[c]] === true) {
                valid = false; // GMI needs every nonbasic variable >= 0
                break;
            }
            let g;
            if (kind === 1) {
                const f = a - Math.floor(a);
                g = f <= f0 ? f / f0 : (1 - f) / (1 - f0);
            }
            else {
                g = a > 0 ? a / f0 : -a / (1 - f0);
            }
            if (g <= 0)
                continue;
            if (relaxNoise && g < TINY) {
                // Noise-sized coefficient (an integral entry stored as
                // k + 1e-15 has a "fractional part" of 1e-15). Dropping it
                // outright would tighten the cut, so the right-hand side
                // gives up the most the term could contribute. A variable
                // with no upper bound keeps its coefficient, which is just
                // left out of the dynamism test.
                const range = rangeOf(tableau, varIndexByCol[c]);
                if (range !== Infinity) {
                    relaxed += g * range;
                }
                else {
                    cut[c] = g;
                }
                continue;
            }
            cut[c] = g;
            if (g > largest)
                largest = g;
            if (g < smallest)
                smallest = g;
        }
        if (!valid || largest === 0)
            continue;
        if (largest / smallest > MAX_DYNAMISM) {
            rangeRejections++;
            continue;
        }
        if (relaxed > MAX_RELAXATION)
            continue;
        appendCutRow(tableau, cut, largest, 1 - relaxed);
        added++;
    }
    return added;
}
/**
 * Append sum_j g_j s_j >= rhs as a tableau row with a new basic slack
 * t = sum_j g_j s_j - rhs, i.e. t = -rhs - sum_j (-g_j) s_j.
 */
function appendCutRow(tableau, cut, largest, rhs) {
    const row = new Float64Array(tableau.width);
    for (let c = 1; c < tableau.width; c++)
        row[c] = cut[c] === 0 ? 0 : -cut[c];
    appendCutTableauRow(tableau, -rhs, row, largest);
}
/**
 * Append a cut row in tableau form, t = rhs - sum_c row[c] s_c with a new
 * basic slack t >= 0 (row[0] is ignored), equilibrated by a power of two so
 * its largest coefficient is near 1. Its slack is registered as a cut slack,
 * so removeSlackCuts may delete the row later.
 *
 * @param largest - Largest |row[c]| (computed by the caller).
 */
function appendCutTableauRow(tableau, rhs, rowCoefficients, largest) {
    const width = tableau.width;
    const row = tableau.height;
    const required = (row + 1) * width;
    if (tableau.matrix.length < required) {
        const grown = allocMatrix(Math.ceil(required * 1.5), tableau.width);
        grown.set(tableau.matrix);
        tableau.matrix = grown;
    }
    const matrix = tableau.matrix;
    const scale = Math.pow(2, -Math.ceil(Math.log2(largest)));
    const rowOffset = row * width;
    matrix[rowOffset] = scale * rhs;
    for (let c = 1; c < width; c++) {
        const a = rowCoefficients[c];
        matrix[rowOffset + c] = a === 0 ? 0 : scale * a;
    }
    tableau.height = row + 1;
    const slackIndex = tableau.getNewElementIndex();
    tableau.varIndexByRow[row] = slackIndex;
    tableau.rowByVarIndex[slackIndex] = row;
    tableau.colByVarIndex[slackIndex] = -1;
    tableau.variablesPerIndex[slackIndex] = new SlackVariable("s" + slackIndex, slackIndex);
    if (slackIndex >= tableau.nVars)
        tableau.nVars = slackIndex + 1;
    let slacks = cutSlacks.get(tableau);
    if (slacks === undefined) {
        slacks = new Set();
        cutSlacks.set(tableau, slacks);
    }
    slacks.add(slackIndex);
    // A recycled index must not inherit another variable's bounds.
    if (slackIndex < tableau.boundRange.length) {
        tableau.boundOffset[slackIndex] = 0;
        tableau.boundSign[slackIndex] = 1;
        tableau.boundRange[slackIndex] = Infinity;
        tableau.boundLower[slackIndex] = 0;
        tableau.boundUpper[slackIndex] = Infinity;
    }
}
/**
 * Delete cut rows at or after `firstCutRow` whose slack is basic and strictly
 * positive: those cuts are not binding at the current optimum, so dropping
 * their rows leaves the basis optimal while making every later pivot
 * cheaper. Binding cuts (slack nonbasic or at zero) stay.
 *
 * @returns The number of rows removed.
 */
function removeSlackCuts(tableau, firstCutRow) {
    const width = tableau.width;
    const matrix = tableau.matrix;
    const varIndexByRow = tableau.varIndexByRow;
    const rowByVarIndex = tableau.rowByVarIndex;
    const slacks = cutSlacks.get(tableau);
    if (slacks === undefined)
        return 0;
    let write = firstCutRow;
    for (let row = firstCutRow; row < tableau.height; row++) {
        const v = varIndexByRow[row];
        // Only a row whose basic variable is a cut's own slack can go: any
        // other basic variable there would take a real constraint with it.
        if (slacks.has(v) && matrix[row * width] > 1e-6) {
            rowByVarIndex[v] = -1;
            tableau.variablesPerIndex[v] = undefined;
            tableau.availableIndexes.push(v);
            slacks.delete(v);
            continue;
        }
        if (write !== row) {
            matrix.copyWithin(write * width, row * width, (row + 1) * width);
            varIndexByRow[write] = v;
            rowByVarIndex[v] = write;
        }
        write++;
    }
    const removed = tableau.height - write;
    tableau.height = write;
    varIndexByRow.length = write;
    return removed;
}

const MAX_PASSES = 10;
const MAX_CHANGES_PER_ROW = 50;
/** Coefficients smaller than this are ignored (too weak to propagate safely). */
const MIN_COEFFICIENT = 1e-9;
/** A bound must move by at least this (relative to max(1, |bound|)) to be applied. */
const MIN_IMPROVEMENT = 1e-6;
/** Activities beyond this are treated as unbounded. */
const HUGE = 1e15;
/**
 * Tighten bounds and big-M coefficients of a fresh tableau in place.
 * Does nothing unless every structural column is nonbasic.
 */
function presolveRootTableau(tableau) {
    var _a;
    const result = {
        feasible: true,
        tightenedBounds: 0,
        tightenedCoefficients: 0,
    };
    const model = tableau.model;
    if (!model)
        return result;
    const width = tableau.width;
    const height = tableau.height;
    for (const variable of model.variables) {
        if (tableau.colByVarIndex[variable.index] === -1)
            return result; // not fresh
    }
    const isInteger = new Uint8Array(width);
    for (let c = 1; c < width; c++) {
        const v = tableau.varIndexByCol[c];
        const offset = v < tableau.boundOffset.length ? tableau.boundOffset[v] : 0;
        if (((_a = tableau.variablesPerIndex[v]) === null || _a === void 0 ? void 0 : _a.isInteger) === true && Number.isInteger(offset)) {
            isInteger[c] = 1;
        }
    }
    // Rows touching a free column are skipped: the reasoning assumes every
    // nonbasic stored variable is >= 0.
    const freeColumns = [];
    for (let c = 1; c < width; c++) {
        if (tableau.unrestrictedVars[tableau.varIndexByCol[c]] === true)
            freeColumns.push(c);
    }
    // Implied upper bounds (stored-variable space) of continuous columns.
    // They are only used here, to propagate and to tighten coefficients:
    // making them explicit bounds changed nothing in the feasible set but
    // gave the simplex redundant bounded columns (Vendor Selection: 1600
    // y <= 1 implied by assignment rows, 3x slower).
    const implied = new Float64Array(width).fill(Infinity);
    const usableRow = (r) => {
        const v = tableau.varIndexByRow[r];
        if (tableau.unrestrictedVars[v] === true || rangeOf(tableau, v) !== Infinity)
            return false;
        const rowOffset = r * width;
        for (let i = 0; i < freeColumns.length; i++) {
            if (tableau.matrix[rowOffset + freeColumns[i]] !== 0)
                return false;
        }
        return true;
    };
    for (let pass = 0; pass < MAX_PASSES; pass++) {
        let changed = false;
        for (let r = 1; r < height && result.feasible; r++) {
            if (!usableRow(r))
                continue;
            // Each call applies at most one bound (the row's data then changes).
            for (let k = 0; k < MAX_CHANGES_PER_ROW; k++) {
                if (!propagateRow(tableau, r, isInteger, implied, result) || !result.feasible) {
                    break;
                }
                changed = true;
            }
        }
        if (!result.feasible || !changed)
            break;
    }
    if (!result.feasible)
        return result;
    for (let r = 1; r < height; r++) {
        if (!usableRow(r))
            continue;
        tightenRowCoefficients(tableau, r, isInteger, implied, result);
    }
    return result;
}
/** One propagation sweep over row r; returns whether any bound moved. */
function propagateRow(tableau, r, isInteger, implied, result) {
    var _a, _b;
    const width = tableau.width;
    const matrix = tableau.matrix;
    const rowOffset = r * width;
    // Minimum activity over s in [0, range]: only negative coefficients count.
    let minActivity = 0;
    let infinite = 0;
    for (let c = 1; c < width; c++) {
        const a = matrix[rowOffset + c];
        if (a >= -MIN_COEFFICIENT)
            continue;
        const range = Math.min(rangeOf(tableau, tableau.varIndexByCol[c]), implied[c]);
        if (range === Infinity || range > HUGE)
            infinite++;
        else
            minActivity += a * range;
    }
    if (infinite > 1)
        return false;
    let changed = false;
    for (let c = 1; c < width; c++) {
        const a = matrix[rowOffset + c];
        if (a < MIN_COEFFICIENT && a > -MIN_COEFFICIENT)
            continue;
        const v = tableau.varIndexByCol[c];
        const range = Math.min(rangeOf(tableau, v), implied[c]);
        const ownInfinite = a < 0 && (range === Infinity || range > HUGE);
        if (infinite - (ownInfinite ? 1 : 0) > 0)
            continue;
        const rest = minActivity - (a < 0 && !ownInfinite ? a * range : 0);
        const slack = matrix[rowOffset] - rest; // sum_{this} a s <= slack
        let lower = 0;
        let upper = range;
        if (a > 0)
            upper = Math.min(upper, slack / a);
        else
            lower = slack / a;
        if (isInteger[c]) {
            upper = Math.floor(upper + 1e-9);
            lower = Math.ceil(lower - 1e-9);
        }
        const raiseLower = lower > MIN_IMPROVEMENT * Math.max(1, Math.abs(lower));
        const cutUpper = upper < range - MIN_IMPROVEMENT * Math.max(1, Math.abs(upper));
        if (!isInteger[c]) {
            // Continuous: record the implied upper bound only.
            if (!cutUpper)
                continue;
            implied[c] = Math.max(upper, 0);
            changed = true;
            continue;
        }
        if (!raiseLower && !cutUpper)
            continue;
        if (lower > upper + 1e-9) {
            result.feasible = false;
            return changed;
        }
        // Stored s maps to x = offset + sign * s.
        const sign = (_a = tableau.boundSign[v]) !== null && _a !== void 0 ? _a : 1;
        const offset = (_b = tableau.boundOffset[v]) !== null && _b !== void 0 ? _b : 0;
        let lb = lowerBoundOf(tableau, v);
        let ub = upperBoundOf(tableau, v);
        const newLo = raiseLower ? lower : 0;
        const newHi = cutUpper ? upper : range;
        if (sign === 1) {
            lb = Math.max(lb, offset + newLo);
            ub = Math.min(ub, offset + newHi);
        }
        else {
            lb = Math.max(lb, offset - newHi);
            ub = Math.min(ub, offset - newLo);
        }
        if (!setVariableBounds(tableau, v, lb, Math.max(lb, ub))) {
            result.feasible = false;
            return changed;
        }
        result.tightenedBounds++;
        changed = true;
        return changed; // row data changed; the next pass recomputes it
    }
    return changed;
}
/** Shrink big-M coefficients of binary columns in row r (one per pass, rows recomputed). */
function tightenRowCoefficients(tableau, r, isInteger, implied, result) {
    const width = tableau.width;
    const matrix = tableau.matrix;
    const rowOffset = r * width;
    for (let round = 0; round < width; round++) {
        // Maximum activity over s in [0, range]: only positive coefficients count.
        let maxActivity = 0;
        for (let c = 1; c < width; c++) {
            const a = matrix[rowOffset + c];
            if (a <= MIN_COEFFICIENT)
                continue;
            const range = Math.min(rangeOf(tableau, tableau.varIndexByCol[c]), implied[c]);
            if (range === Infinity || range > HUGE)
                return;
            maxActivity += a * range;
        }
        const b = matrix[rowOffset];
        let applied = false;
        for (let c = 1; c < width && !applied; c++) {
            const a = matrix[rowOffset + c];
            if (!isInteger[c] || (a < MIN_COEFFICIENT && a > -MIN_COEFFICIENT))
                continue;
            if (rangeOf(tableau, tableau.varIndexByCol[c]) !== 1)
                continue;
            const tol = 1e-9 * Math.max(1, Math.abs(b));
            if (a > 0) {
                const rest = maxActivity - a;
                // Row redundant at s_k = 0 but binding at s_k = 1.
                if (rest < b - tol && rest + a > b + tol) {
                    const d = b - rest;
                    matrix[rowOffset + c] = a - d;
                    matrix[rowOffset] = b - d;
                    applied = true;
                }
            }
            else {
                // Row redundant at s_k = 1: shrink |a| until it just is.
                const tightened = b - maxActivity;
                if (maxActivity > b + tol && tightened > a + tol) {
                    matrix[rowOffset + c] = tightened;
                    applied = true;
                }
            }
        }
        if (!applied)
            return;
        result.tightenedCoefficients++;
    }
}

const EPS$2 = 1e-9;
const MIN_VIOLATION = 1e-6;
/**
 * A lifted cover cut from one row at the LP point, or null if the row is not
 * an all-binary knapsack or no violated cover is found.
 */
function separateCoverCut(row, variableData) {
    let capacity = row.rhs;
    const index = [];
    const weight = [];
    const complemented = [];
    const z = [];
    let total = 0;
    for (let k = 0; k < row.index.length; k++) {
        const a = row.coef[k];
        if (a > -1e-12 && a < 1e-12)
            continue;
        const v = row.index[k];
        const d = variableData(v);
        if (d.ub - d.lb < EPS$2) {
            capacity -= a * d.lb; // fixed
            continue;
        }
        if (!d.integer || d.lb !== 0 || d.ub !== 1)
            return null;
        index.push(v);
        if (a > 0) {
            weight.push(a);
            complemented.push(false);
            z.push(d.x);
            total += a;
        }
        else {
            // a x = a - a z with z = 1 - x
            capacity -= a;
            weight.push(-a);
            complemented.push(true);
            z.push(1 - d.x);
            total -= a;
        }
    }
    const n = index.length;
    const tolerance = EPS$2 * Math.max(1, Math.abs(capacity));
    if (n < 2 || capacity < -tolerance || total <= capacity + tolerance)
        return null;
    // Greedy cover: cheapest loss of violation per unit of weight first.
    const order = Array.from({ length: n }, (_, k) => k).sort((p, q) => (1 - z[p]) / weight[p] - (1 - z[q]) / weight[q] || weight[q] - weight[p] || p - q);
    const inCover = new Uint8Array(n);
    let sum = 0;
    for (const k of order) {
        inCover[k] = 1;
        sum += weight[k];
        if (sum > capacity + tolerance)
            break;
    }
    if (sum <= capacity + tolerance)
        return null;
    // Minimal cover: drop members with the smallest z* while it stays a cover.
    const members = order.filter((k) => inCover[k] === 1).sort((p, q) => z[p] - z[q] || p - q);
    for (const k of members) {
        if (sum - weight[k] > capacity + tolerance) {
            inCover[k] = 0;
            sum -= weight[k];
        }
    }
    let size = 0;
    let lhs = 0;
    const coverWeights = [];
    for (let k = 0; k < n; k++) {
        if (inCover[k] === 0)
            continue;
        size++;
        lhs += z[k];
        coverWeights.push(weight[k]);
    }
    if (size < 2)
        return null;
    // Balas lifting for variables outside the cover.
    coverWeights.sort((p, q) => q - p);
    const mu = [0];
    for (const w of coverWeights)
        mu.push(mu[mu.length - 1] + w);
    const coefficient = new Float64Array(n);
    for (let k = 0; k < n; k++) {
        if (inCover[k] === 1) {
            coefficient[k] = 1;
            continue;
        }
        let h = 0;
        while (h + 1 < mu.length && mu[h + 1] <= weight[k] + tolerance)
            h++;
        coefficient[k] = h;
        lhs += h * z[k];
    }
    const violation = lhs - (size - 1);
    if (violation <= MIN_VIOLATION)
        return null;
    // Back to x: z = x keeps the coefficient; z = 1 - x negates it and moves it right.
    const alpha = new Map();
    let beta = size - 1;
    let normSq = 0;
    for (let k = 0; k < n; k++) {
        const g = coefficient[k];
        if (g === 0)
            continue;
        if (complemented[k]) {
            alpha.set(index[k], -g);
            beta -= g;
        }
        else {
            alpha.set(index[k], g);
        }
        normSq += g * g;
    }
    return { alpha, beta, efficacy: violation / Math.sqrt(normSq) };
}

const MIN_FRACTION = 0.05;
const MAX_AGGREGATIONS = 3;
const MAX_DELTAS = 8;
const MIN_EFFICACY = 1e-4;
const MAX_PARALLELISM = 0.1;
const EPS$1 = 1e-9;
/**
 * Capture the rows of a fresh tableau (every structural nonbasic, every row
 * slack basic) in x-space. Rows touching free variables are skipped.
 */
function captureOriginalRows(tableau) {
    var _a, _b;
    const model = tableau.model;
    if (!model)
        return null;
    for (const variable of model.variables) {
        if (tableau.colByVarIndex[variable.index] === -1)
            return null; // not fresh
    }
    const width = tableau.width;
    const matrix = tableau.matrix;
    const rows = [];
    const rowsOf = new Map();
    const vub = new Map();
    for (let r = 1; r < tableau.height; r++) {
        const offset = r * width;
        const index = [];
        const coef = [];
        // Row form slack = b - sum a s >= 0, i.e. sum a s <= b, with s = sign (x - o).
        let rhs = matrix[offset];
        let free = false;
        for (let c = 1; c < width; c++) {
            const a = matrix[offset + c];
            if (a === 0)
                continue;
            const v = tableau.varIndexByCol[c];
            if (tableau.unrestrictedVars[v] === true) {
                free = true;
                break;
            }
            const sign = (_a = tableau.boundSign[v]) !== null && _a !== void 0 ? _a : 1;
            const o = (_b = tableau.boundOffset[v]) !== null && _b !== void 0 ? _b : 0;
            const ax = a * sign;
            index.push(v);
            coef.push(ax);
            rhs += ax * o;
        }
        if (free || index.length === 0)
            continue;
        if (index.length === 2 && Math.abs(rhs) < 1e-12) {
            for (let k = 0; k < 2; k++) {
                const x = index[k];
                const y = index[1 - k];
                const isInt = (v) => isIntegerForCuts(tableau, v);
                if (!isInt(x) && isInt(y) && coef[k] > 0 && coef[1 - k] < 0) {
                    const u = -coef[1 - k] / coef[k];
                    const known = vub.get(x);
                    if (known === undefined || u < known.u)
                        vub.set(x, { y, u });
                }
            }
        }
        const id = rows.length;
        rows.push({ index, coef, rhs });
        for (const v of index) {
            let list = rowsOf.get(v);
            if (list === undefined)
                rowsOf.set(v, (list = []));
            list.push(id);
        }
    }
    return { rows, rowsOf, vub };
}
/**
 * Separate c-MIR cuts from the captured rows at the current LP optimum and
 * append up to `maxCuts` of the most efficacious ones to the tableau.
 *
 * @returns The number of cuts added.
 */
function addMirCuts(tableau, original, maxCuts) {
    if (maxCuts <= 0)
        return 0;
    const cuts = separateMirCuts(tableau, original);
    cuts.sort((p, q) => q.efficacy - p.efficacy);
    // Skip cuts nearly parallel to one already taken (HiGHS uses cosine 0.1).
    const taken = [];
    let added = 0;
    for (let k = 0; k < cuts.length && added < maxCuts; k++) {
        const cut = cuts[k];
        if (taken.some((other) => cosine(cut.alpha, other.alpha) > MAX_PARALLELISM))
            continue;
        if (addLinearCut(tableau, cut.alpha, cut.beta)) {
            taken.push(cut);
            added++;
        }
    }
    return added;
}
/** c-MIR and cover cuts from the captured original rows at the current LP optimum. */
function separateMirCuts(tableau, original) {
    if (!tableau.model)
        return [];
    const data = new Map();
    const variableData = (v) => {
        let d = data.get(v);
        if (d === undefined) {
            tableau.variablesPerIndex[v];
            const integer = isIntegerForCuts(tableau, v);
            let lb = lowerBoundOf(tableau, v);
            let ub = upperBoundOf(tableau, v);
            if (integer) {
                lb = Math.ceil(lb - EPS$1);
                ub = Math.floor(ub + EPS$1);
            }
            d = { lb, ub, x: actualValue(tableau, v), integer };
            data.set(v, d);
        }
        return d;
    };
    const cuts = [];
    for (let r = 0; r < original.rows.length; r++) {
        const cut = separateFromRow(original, r, variableData);
        if (cut !== null)
            cuts.push(cut);
        // All-binary rows also get a lifted cover cut (cover.ts).
        const cover = separateCoverCut(original.rows[r], variableData);
        if (cover !== null)
            cuts.push(cover);
    }
    return cuts;
}
/** Best c-MIR cut from row r, aggregating along continuous variables if needed. */
function separateFromRow(original, start, variableData) {
    var _a, _b;
    // Aggregated row as a dense map.
    const row = new Map();
    const base = original.rows[start];
    for (let k = 0; k < base.index.length; k++)
        row.set(base.index[k], base.coef[k]);
    let rhs = base.rhs;
    const used = new Set([start]);
    let best = null;
    for (let aggregation = 0; aggregation <= MAX_AGGREGATIONS; aggregation++) {
        const cut = cmir(row, rhs, variableData, original.vub);
        if (cut !== null && (best === null || cut.efficacy > best.efficacy))
            best = cut;
        if (aggregation === MAX_AGGREGATIONS)
            break;
        // Eliminate the continuous variable farthest from its bounds.
        let pick = -1;
        let pickDistance = EPS$1;
        for (const [v, a] of row) {
            if (Math.abs(a) < EPS$1)
                continue;
            const d = variableData(v);
            if (d.integer)
                continue;
            const distance = Math.min(d.x - d.lb, d.ub - d.x);
            if (distance > pickDistance) {
                pickDistance = distance;
                pick = v;
            }
        }
        if (pick === -1)
            break;
        const a = row.get(pick);
        let partner = -1;
        let lambda = 0;
        for (const id of (_a = original.rowsOf.get(pick)) !== null && _a !== void 0 ? _a : []) {
            if (used.has(id))
                continue;
            const other = original.rows[id];
            const k = other.index.indexOf(pick);
            const b = other.coef[k];
            // Only nonnegative multiples of <= rows may be added.
            if (b === 0 || Math.sign(b) === Math.sign(a))
                continue;
            partner = id;
            lambda = -a / b;
            break;
        }
        if (partner === -1)
            break;
        used.add(partner);
        const other = original.rows[partner];
        for (let k = 0; k < other.index.length; k++) {
            const v = other.index[k];
            const value = ((_b = row.get(v)) !== null && _b !== void 0 ? _b : 0) + lambda * other.coef[k];
            if (Math.abs(value) < 1e-12)
                row.delete(v);
            else
                row.set(v, value);
        }
        row.delete(pick);
        rhs += lambda * other.rhs;
    }
    return best;
}
/**
 * c-MIR on one (aggregated) row sum a_v x_v <= rhs. Returns the most
 * efficacious violated cut over the candidate deltas and complementations.
 */
function cmir(row, rhs, variableData, vub) {
    var _a, _b;
    // Bound substitution. Continuous: x = lb + x' or x = ub - x' (closest
    // bound); keep only negative coefficients (s = sum -c x' >= 0).
    let beta = rhs;
    const contIndex = [];
    const contCoef = []; // coefficient c on x' (< 0 kept)
    const contAtUpper = [];
    const contVub = [];
    let sStar = 0;
    const integerPart = new Map();
    for (const [v, a] of row) {
        if (a === 0)
            continue;
        const d = variableData(v);
        if (d.integer) {
            integerPart.set(v, ((_a = integerPart.get(v)) !== null && _a !== void 0 ? _a : 0) + a);
            continue;
        }
        // Variable upper bound x <= u y when it is the closest bound:
        // x = u y - x' moves a u onto y and leaves -a on x' >= 0 (relaxed
        // away when -a > 0, which is the flow-cover case for inflows).
        const variableBound = vub.get(v);
        if (variableBound !== undefined) {
            const yData = variableData(variableBound.y);
            const vubDistance = Math.max(0, variableBound.u * yData.x - d.x);
            if (vubDistance < d.x - d.lb && (d.ub === Infinity || vubDistance < d.ub - d.x)) {
                integerPart.set(variableBound.y, ((_b = integerPart.get(variableBound.y)) !== null && _b !== void 0 ? _b : 0) + a * variableBound.u);
                if (a > 0) {
                    contIndex.push(v);
                    contCoef.push(-a);
                    contAtUpper.push(false);
                    contVub.push(variableBound);
                    sStar += a * vubDistance;
                }
                continue;
            }
        }
        const useUpper = d.lb === -Infinity || (d.ub !== Infinity && d.ub - d.x < d.x - d.lb);
        if (useUpper && d.ub === Infinity)
            return null;
        const bound = useUpper ? d.ub : d.lb;
        beta -= a * bound;
        const c = useUpper ? -a : a;
        if (c >= 0)
            continue; // relaxed away
        contIndex.push(v);
        contCoef.push(c);
        contAtUpper.push(useUpper);
        contVub.push(null);
        sStar += -c * (useUpper ? d.ub - d.x : d.x - d.lb);
    }
    const intIndex = [];
    const intCoef = [];
    for (const [v, a] of integerPart) {
        if (Math.abs(a) < 1e-12)
            continue;
        if (variableData(v).lb === -Infinity)
            return null;
        intIndex.push(v);
        intCoef.push(a);
    }
    if (intIndex.length === 0)
        return null;
    // Integers shifted to their lower bound: y = x - lb in [0, u'].
    const n = intIndex.length;
    const y = new Float64Array(n);
    const yUb = new Float64Array(n);
    let shift = 0;
    for (let k = 0; k < n; k++) {
        const d = variableData(intIndex[k]);
        y[k] = d.x - d.lb;
        yUb[k] = d.ub - d.lb;
        shift += intCoef[k] * d.lb;
    }
    const betaShifted = beta - shift;
    // Candidate deltas (as in HiGHS's c-MIR): |a| of integers away from
    // zero; with no continuous part, the gcd of integral coefficients;
    // delta = 1; and max |a| + 1. On integral rows the |a| deltas alone often
    // make beta/delta integral and the MIR trivial (MIPLIB qnet1).
    const deltas = [];
    const addDelta = (delta) => {
        if (delta > 1e-6 && !deltas.some((d) => Math.abs(d - delta) < 1e-9 * Math.max(1, delta))) {
            deltas.push(delta);
        }
    };
    let maxAbs = 0;
    for (let k = 0; k < n; k++) {
        const magnitude = Math.abs(intCoef[k]);
        if (magnitude > maxAbs)
            maxAbs = magnitude;
        if (y[k] <= EPS$1 || deltas.length >= MAX_DELTAS)
            continue;
        addDelta(magnitude);
    }
    if (deltas.length === 0)
        return null;
    if (contIndex.length === 0 && deltas.length >= 2 && deltas.every(isNearInteger)) {
        let g = 0;
        for (const d of deltas)
            g = gcd(g, Math.round(d));
        if (g > 0)
            addDelta(g);
    }
    addDelta(1);
    addDelta(maxAbs + 1);
    // Start with integers closer to their upper bound complemented.
    const complemented = new Uint8Array(n);
    for (let k = 0; k < n; k++) {
        if (yUb[k] !== Infinity && 2 * y[k] > yUb[k])
            complemented[k] = 1;
    }
    const evaluate = (delta) => mirCut(intIndex, intCoef, y, yUb, complemented, betaShifted, delta, contIndex, contCoef, contAtUpper, contVub, sStar, variableData);
    let best = null;
    let bestDelta = 0;
    for (const delta of deltas) {
        const cut = evaluate(delta);
        if (cut !== null && (best === null || cut.efficacy > best.efficacy)) {
            best = cut;
            bestDelta = delta;
        }
    }
    if (best === null)
        return null;
    for (const divisor of [2, 4, 8]) {
        const cut = evaluate(bestDelta / divisor);
        if (cut !== null && cut.efficacy > best.efficacy)
            best = cut;
    }
    // Greedy complement flips: keep a flip only if it raises efficacy.
    for (let k = 0; k < n; k++) {
        if (yUb[k] === Infinity || y[k] <= EPS$1)
            continue;
        complemented[k] ^= 1;
        const cut = evaluate(bestDelta);
        if (cut !== null && cut.efficacy > best.efficacy)
            best = cut;
        else
            complemented[k] ^= 1;
    }
    return best;
}
/** The MIR cut for one delta and complementation, in x-space, or null. */
function mirCut(intIndex, intCoef, y, yUb, complemented, betaShifted, delta, contIndex, contCoef, contAtUpper, contVub, sStar, variableData) {
    var _a, _b, _c, _d, _e, _f;
    const n = intIndex.length;
    // Complementing y = u' - y' flips the coefficient and moves a * u' to the rhs.
    let beta = betaShifted;
    for (let k = 0; k < n; k++)
        if (complemented[k])
            beta -= intCoef[k] * yUb[k];
    const scaled = beta / delta;
    const f0 = scaled - Math.floor(scaled);
    if (f0 < MIN_FRACTION || f0 > 1 - MIN_FRACTION)
        return null;
    const gamma = Math.floor(scaled);
    const h = 1 / (delta * (1 - f0));
    // Cut in (y', s): sum g_k y'_k - h s <= gamma.
    const alpha = new Map();
    let betaX = gamma;
    let lhsStar = 0;
    let normSq = 0;
    for (let k = 0; k < n; k++) {
        const a = complemented[k] ? -intCoef[k] : intCoef[k];
        const d = a / delta;
        const fd = d - Math.floor(d);
        const g = Math.floor(d) + Math.max(0, fd - f0) / (1 - f0);
        if (g === 0)
            continue;
        const v = intIndex[k];
        const lb = variableData(v).lb;
        const yValue = complemented[k] ? yUb[k] - y[k] : y[k];
        lhsStar += g * yValue;
        // y' = x - lb, or y' = u' - (x - lb) = ub - x when complemented.
        if (complemented[k]) {
            alpha.set(v, ((_a = alpha.get(v)) !== null && _a !== void 0 ? _a : 0) - g);
            betaX -= g * (lb + yUb[k]);
        }
        else {
            alpha.set(v, ((_b = alpha.get(v)) !== null && _b !== void 0 ? _b : 0) + g);
            betaX += g * lb;
        }
    }
    lhsStar -= h * sStar;
    // -h s = -h sum (-c) x' with x' = x - lb or ub - x.
    for (let k = 0; k < contIndex.length; k++) {
        const v = contIndex[k];
        const w = -h * -contCoef[k]; // coefficient on x' in the cut (<= 0)
        const d = variableData(v);
        const bound = contVub[k];
        if (bound !== null) {
            // x' = u y - x
            alpha.set(bound.y, ((_c = alpha.get(bound.y)) !== null && _c !== void 0 ? _c : 0) + w * bound.u);
            alpha.set(v, ((_d = alpha.get(v)) !== null && _d !== void 0 ? _d : 0) - w);
        }
        else if (contAtUpper[k]) {
            alpha.set(v, ((_e = alpha.get(v)) !== null && _e !== void 0 ? _e : 0) - w);
            betaX -= w * d.ub;
        }
        else {
            alpha.set(v, ((_f = alpha.get(v)) !== null && _f !== void 0 ? _f : 0) + w);
            betaX += w * d.lb;
        }
    }
    const violation = lhsStar - gamma;
    if (violation <= 1e-6 * Math.max(1, Math.abs(gamma)))
        return null;
    // Active norm: terms that cannot increase the left-hand side from the LP
    // point (positive coefficient at the lower bound, negative at the upper)
    // do not dilute efficacy.
    for (const [v, value] of alpha) {
        const d = variableData(v);
        if (value > 0 && d.x <= d.lb + EPS$1)
            continue;
        if (value < 0 && d.x >= d.ub - EPS$1)
            continue;
        normSq += value * value;
    }
    if (normSq === 0)
        return null;
    const efficacy = violation / Math.sqrt(normSq);
    if (efficacy < MIN_EFFICACY)
        return null;
    return { alpha, beta: betaX, efficacy };
}
/**
 * Append sum_j alpha_j x_j <= beta (structural variables) to the current
 * tableau: its slack t = beta - sum alpha x is written in the nonbasic
 * stored variables by substituting basic variables' rows.
 *
 * @returns False if the cut is numerically unusable.
 */
function addLinearCut(tableau, alpha, beta) {
    var _a;
    const width = tableau.width;
    const matrix = tableau.matrix;
    const row = new Float64Array(width);
    let rhs = beta;
    for (const [v, a] of alpha) {
        if (a === 0)
            continue;
        rhs -= a * actualValue(tableau, v);
        const sign = (_a = tableau.boundSign[v]) !== null && _a !== void 0 ? _a : 1;
        const col = tableau.colByVarIndex[v];
        if (col !== -1 && col !== undefined) {
            row[col] += a * sign;
        }
        else {
            const r = tableau.rowByVarIndex[v];
            const offset = r * width;
            for (let c = 1; c < width; c++) {
                const m = matrix[offset + c];
                if (m !== 0)
                    row[c] -= a * sign * m;
            }
        }
    }
    let largest = 0;
    let smallest = Infinity;
    for (let c = 1; c < width; c++) {
        const m = Math.abs(row[c]);
        if (m < 1e-11) {
            row[c] = 0;
            continue;
        }
        if (m > largest)
            largest = m;
        if (m < smallest)
            smallest = m;
    }
    if (largest === 0 || largest / smallest > 1e8)
        return false;
    appendCutTableauRow(tableau, rhs, row, largest);
    return true;
}
/**
 * Integrality as c-MIR sees it: implied integers count as continuous, so
 * variable-bound substitutions (flow covers) apply to them; relaxing their
 * integrality keeps the cuts valid.
 */
function isIntegerForCuts(tableau, v) {
    var _a, _b;
    const variable = tableau.variablesPerIndex[v];
    if ((variable === null || variable === void 0 ? void 0 : variable.isInteger) !== true)
        return false;
    return ((_b = (_a = tableau.model) === null || _a === void 0 ? void 0 : _a.impliedIntegers) === null || _b === void 0 ? void 0 : _b.has(variable.id)) !== true;
}
function isNearInteger(value) {
    return Math.abs(value - Math.round(value)) < 1e-9 * Math.max(1, Math.abs(value));
}
function gcd(a, b) {
    while (b !== 0) {
        const t = a % b;
        a = b;
        b = t;
    }
    return a;
}
function cosine(p, q) {
    let dot = 0;
    let pp = 0;
    let qq = 0;
    for (const [v, a] of p) {
        pp += a * a;
        const b = q.get(v);
        if (b !== undefined)
            dot += a * b;
    }
    for (const b of q.values())
        qq += b * b;
    return pp === 0 || qq === 0 ? 0 : Math.abs(dot) / Math.sqrt(pp * qq);
}

/** Helper to create a BranchCut object. */
function createCut$2(type, varIndex, value) {
    return { type, varIndex, value };
}
/** Helper to create a Branch node. */
function createBranch$2(relaxedEvaluation, cuts) {
    return { relaxedEvaluation, cuts };
}
/**
 * Create the default (basic) branch-and-cut service.
 *
 * Uses best-first node selection via a min-heap, most-fractional branching,
 * and optional MIR cuts. Suitable for small-to-medium MIP instances.
 *
 * @returns A BranchAndCutService with applyCuts and branchAndCut methods.
 */
function createBranchAndCutService() {
    const applyMIRCuts = (tableau) => {
        var _a;
        if ((_a = tableau.model) === null || _a === void 0 ? void 0 : _a.useMIRCuts) {
            // Optimization: reuse previous "after" as next "before" to avoid redundant computation
            let fractionalVolume = tableau.computeFractionalVolume(true);
            while (fractionalVolume > 0) {
                tableau.applyMIRCuts();
                tableau.simplex();
                const fractionalVolumeAfter = tableau.computeFractionalVolume(true);
                if (fractionalVolumeAfter >= 0.9 * fractionalVolume) {
                    break;
                }
                fractionalVolume = fractionalVolumeAfter;
            }
        }
    };
    // Branching bounds become column bounds (bounds.ts) instead of added
    // rows: the tableau keeps its size at every depth and the parent basis
    // stays dual feasible. MIR cuts read raw tableau rows and optional
    // objectives carry extra pivoted state, so those keep the row path.
    const usesBoundBranching = (tableau) => {
        const model = tableau.model;
        if (!model || model.useMIRCuts || tableau.optionalObjectives.length > 0)
            return false;
        const integerVariables = model.integerVariables;
        for (let i = 0; i < integerVariables.length; i++) {
            if (tableau.unrestrictedVars[integerVariables[i].index] === true)
                return false;
        }
        return true;
    };
    /** Tighten one variable bound; false if the bounds became empty. */
    const tightenBound = (tableau, cut) => {
        let lb = lowerBoundOf(tableau, cut.varIndex);
        let ub = upperBoundOf(tableau, cut.varIndex);
        if (cut.type === "min") {
            lb = Math.max(lb, cut.value);
        }
        else {
            ub = Math.min(ub, cut.value);
        }
        return setVariableBounds(tableau, cut.varIndex, lb, ub);
    };
    const solveNode = (tableau, boundsOk) => {
        if (!boundsOk) {
            tableau.feasible = false;
            return;
        }
        tableau.simplex();
        applyMIRCuts(tableau);
    };
    const applyCuts = (tableau, branchingCuts) => {
        tableau.restore();
        if (usesBoundBranching(tableau)) {
            let boundsOk = true;
            for (let c = 0; boundsOk && c < branchingCuts.length; c++) {
                boundsOk = tightenBound(tableau, branchingCuts[c]);
            }
            solveNode(tableau, boundsOk);
            return;
        }
        tableau.addCutConstraints(branchingCuts);
        solveNode(tableau, true);
    };
    // Plunging: solve one child directly from its parent's optimal tableau by
    // adding only the new bound row. The parent basis stays dual feasible, so
    // phase 1 runs as a dual simplex and usually needs a pivot or two, instead
    // of restoring the root and re-solving every bound on the path.
    const applyCutInPlace = (tableau, cut) => {
        if (usesBoundBranching(tableau)) {
            solveNode(tableau, tightenBound(tableau, cut));
            return;
        }
        tableau.addCutConstraints([cut]);
        solveNode(tableau, true);
    };
    const branchAndCut = (tableau) => {
        var _a, _b, _c, _d, _e, _f, _g, _h, _j;
        const branches = new BranchMinHeap();
        let iterations = 0;
        const tolerance = (_b = (_a = tableau.model) === null || _a === void 0 ? void 0 : _a.tolerance) !== null && _b !== void 0 ? _b : 0;
        let toleranceFlag = true;
        const hasTimeout = !!((_c = tableau.model) === null || _c === void 0 ? void 0 : _c.timeout);
        let terminalTime = 1e99;
        if (hasTimeout) {
            terminalTime = Date.now() + tableau.model.timeout;
        }
        let bestEvaluation = Infinity;
        let incumbentValues = null;
        // On the column-bounds path the incumbent's tableau is kept as a
        // snapshot: re-solving its node from the root by its branching bounds
        // would miss reduced-cost fixings and could return a fractional
        // vertex of the same LP. The rows path re-solves as before.
        let bestBranch = null;
        let bestSnapshot = null;
        const bestOptionalObjectivesEvaluations = [];
        // Cache optionalObjectives reference to avoid repeated property lookups in hot loop
        const optionalObjectives = tableau.optionalObjectives;
        const nOptionalObjectives = optionalObjectives.length;
        for (let oInit = 0; oInit < nOptionalObjectives; oInit += 1) {
            bestOptionalObjectivesEvaluations.push(Infinity);
        }
        // Objective integrality: if every variable with a nonzero objective
        // coefficient is integer and every such coefficient is integral, any
        // integer-feasible objective value is integral, so a node whose LP
        // bound rounds up to the incumbent cannot improve on it. Rounding is
        // to multiples of the coefficients' GCD (e.g. all costs multiples of 5).
        let objectiveIsIntegral = nOptionalObjectives === 0;
        let objectiveStep = 0;
        const gcd = (a, b) => {
            while (b !== 0) {
                const t = a % b;
                a = b;
                b = t;
            }
            return a;
        };
        const modelVariables = (_e = (_d = tableau.model) === null || _d === void 0 ? void 0 : _d.variables) !== null && _e !== void 0 ? _e : [];
        for (let v = 0; objectiveIsIntegral && v < modelVariables.length; v++) {
            const variable = modelVariables[v];
            if (variable.cost === 0)
                continue;
            const integral = variable.isInteger || ((_g = (_f = tableau.model) === null || _f === void 0 ? void 0 : _f.integralContinuous) === null || _g === void 0 ? void 0 : _g.has(variable.id)) === true;
            if (!integral || !Number.isInteger(variable.cost)) {
                objectiveIsIntegral = false;
            }
            else {
                objectiveStep = gcd(objectiveStep, Math.abs(variable.cost));
            }
        }
        if (objectiveStep === 0)
            objectiveIsIntegral = false;
        const cannotImprove = (bound) => {
            if (!objectiveIsIntegral)
                return bound >= bestEvaluation;
            // Subtracting a tolerance only makes the rounding more conservative.
            const slack = 1e-6 * Math.max(1, Math.abs(bound));
            return Math.ceil((bound - slack) / objectiveStep) * objectiveStep >= bestEvaluation;
        };
        // Root presolve on the fresh tableau (bound propagation and big-M
        // coefficient tightening); only on the column-bounds path, before the
        // first pivot.
        // The (presolved) original rows are kept for c-MIR separation.
        let originalRows = null;
        if (usesBoundBranching(tableau) && tableau.pivotCount === 0) {
            if (!presolveRootTableau(tableau).feasible) {
                tableau.feasible = false;
                tableau.branchAndCutIterations = 0;
                return;
            }
            originalRows = captureOriginalRows(tableau);
        }
        const branch = createBranch$2(-Infinity, []);
        let acceptableThreshold;
        branches.push(branch);
        // Child to solve next in place (see applyCutInPlace), with its new cut.
        let diveBranch = null;
        let diveCut = null;
        // Queued siblings keep a snapshot of their parent's optimal tableau so
        // they resume with one added row instead of re-solving from the root.
        // Optional objectives carry extra pivoted state, so they opt out.
        const SNAPSHOT_BUDGET_BYTES = 256 * 1024 * 1024;
        const useSnapshots = nOptionalObjectives === 0;
        // Whether a snapshot pays off depends on how pivot cost compares with
        // a matrix copy, which varies with size and sparsity. Estimate both
        // routes as we go, in deterministic work units (never the clock, so
        // the tree does not depend on machine speed): a pivot costs one unit
        // per tableau cell, a copy COPY_COST per cell. Track the average cost
        // per path row when re-solving from the root, and the full cost of the
        // snapshot route (copy, load, in-place solve). Snapshot a sibling only
        // when re-solving its path is expected to cost more. Until both are
        // measured, snapshot (see shouldSnapshot).
        const COPY_COST = 0.1;
        const EMA_WEIGHT = 0.1;
        let restoreWorkPerCut = -1;
        let snapshotRouteWork = -1;
        const ema = (avg, sample) => avg < 0 ? sample : avg + EMA_WEIGHT * (sample - avg);
        const shouldSnapshot = (depth) => {
            // Until both routes are measured, snapshot: a copy costs about
            // 0.2 pivots' worth of work, while a restore re-solves every bound
            // on the path. Sampling restores first cost Vendor Selection
            // (1692x1641) ~600 pivots for nothing.
            if (restoreWorkPerCut < 0 || snapshotRouteWork < 0)
                return true;
            return restoreWorkPerCut * depth > snapshotRouteWork;
        };
        let snapshotBytes = 0;
        // Consumed or discarded snapshots are recycled: on small tableaus
        // allocating one per queued sibling made garbage collection ~9% of
        // the run (MIPLIB mas76, ~300k nodes).
        const snapshotPool = [];
        const SNAPSHOT_POOL_SIZE = 32;
        const takeSnapshot = () => { var _a; return tableau.snapshot((_a = snapshotPool.pop()) !== null && _a !== void 0 ? _a : null); };
        const releaseSnapshot = (snap) => {
            if (snapshotPool.length < SNAPSHOT_POOL_SIZE)
                snapshotPool.push(snap);
        };
        // Node selection: plunge, then backtrack to the most recent sibling
        // (cheap, since its parent snapshot is fresh), and every
        // BEST_BOUND_EVERY selections jump to the best-bound node so the
        // global bound keeps moving. Pure depth-first is fast on some
        // instances but stalls badly on others (MIPLIB bell3a); pure
        // best-first loses the warm start. Siblings live in both the heap
        // and this stack; `done` marks the copy already processed.
        const BEST_BOUND_EVERY = tableau.model.bestBoundEvery;
        const guidedDive = tableau.model.guidedDive;
        const recentSiblings = [];
        let selections = 0;
        const nextFromHeap = () => {
            let b = branches.pop();
            while (b !== undefined && b.done)
                b = branches.pop();
            return b;
        };
        const selectNode = () => {
            selections++;
            if (selections % BEST_BOUND_EVERY !== 0) {
                while (recentSiblings.length > 0) {
                    const candidate = recentSiblings.pop();
                    if (!candidate.done)
                        return candidate;
                }
            }
            return nextFromHeap();
        };
        // Branching-variable selection: reliability branching (Achterberg,
        // Koch and Martin 2005). Score fractional candidates by pseudocosts;
        // a candidate whose pseudocosts rest on fewer than RELIABILITY
        // observations is strong branched instead: both children are solved
        // from a snapshot of this node, and the measured gains score it and
        // seed its pseudocosts. Strong branching stops after LOOKAHEAD
        // candidates in a row fail to beat the best, and its pivots are
        // capped relative to the search's (deterministic work, no clock).
        // The rows path (MIR cuts, optional objectives) keeps the
        // most-fractional rule.
        const pseudocosts = new Pseudocosts(tableau.nVars);
        const strongBranching = usesBoundBranching(tableau);
        // Feasibility models (no objective) gain nothing from strong
        // branching (every gain is zero) or from cuts (the bound is always
        // zero): Sudoku took 4 nodes and 285 pivots with them, 1 and 140
        // without.
        const hasObjective = modelVariables.some((variable) => variable.cost !== 0);
        const LOOKAHEAD = 4;
        const MAX_STRONG_CANDIDATES = 10;
        let strongPivots = 0;
        const candidateIndex = [];
        const candidateValue = [];
        const candidateFraction = [];
        const candidateScore = [];
        const candidateOrder = [];
        // Strong-branching child LPs stop after STRONG_PIVOT_FACTOR times the
        // average in-place node solve, at least STRONG_MIN_PIVOTS (SCIP limits
        // them similarly): from the node's dual-feasible basis the objective
        // reached is still a valid bound. Tighter caps lose infeasibility
        // proofs (MIPLIB enigma: 10x the nodes at 2x/10); no cap leaves
        // mod010-size tableaus spending most pivots in strong branching.
        // 4x/50 had the best shifted geometric mean over MIPLIB 3.
        const STRONG_PIVOT_FACTOR = 4;
        const STRONG_WORK_ALLOWANCE = 2e8;
        const STRONG_MIN_PIVOTS = 50;
        let nodePivotAverage = -1;
        const strongBranchGain = (cut, nodeEvaluation) => {
            const pivotsBefore = tableau.pivotCount;
            tableau.dualIterationLimit =
                nodePivotAverage < 0
                    ? 0
                    : Math.max(STRONG_MIN_PIVOTS, Math.ceil(STRONG_PIVOT_FACTOR * nodePivotAverage));
            applyCutInPlace(tableau, cut);
            tableau.dualIterationLimit = 0;
            strongPivots += tableau.pivotCount - pivotsBefore;
            return tableau.feasible ? tableau.evaluation - nodeEvaluation : Infinity;
        };
        // Children strong branching proved infeasible for the chosen variable.
        let chosenDownInfeasible = false;
        let chosenUpInfeasible = false;
        const selectBranchVariable = (nodeEvaluation) => {
            chosenDownInfeasible = false;
            chosenUpInfeasible = false;
            if (!strongBranching || !hasObjective) {
                const variable = tableau.getMostFractionalVar();
                return { varIndex: variable.index, value: variable.value };
            }
            const integerVariables = tableau.model.integerVariables;
            const matrix = tableau.matrix;
            const width = tableau.width;
            const rowByVarIndex = tableau.rowByVarIndex;
            const precision = tableau.precision;
            candidateIndex.length = 0;
            candidateValue.length = 0;
            candidateFraction.length = 0;
            for (let v = 0; v < integerVariables.length; v++) {
                const varIndex = integerVariables[v].index;
                const row = rowByVarIndex[varIndex];
                if (row === -1)
                    continue;
                const value = toActual(tableau, varIndex, matrix[row * width]);
                const f = value - Math.floor(value);
                if (f <= precision || f >= 1 - precision)
                    continue;
                candidateIndex.push(varIndex);
                candidateValue.push(value);
                candidateFraction.push(f);
            }
            const n = candidateIndex.length;
            let best = 0;
            let bestScore = -Infinity;
            candidateScore.length = n;
            candidateOrder.length = 0;
            for (let i = 0; i < n; i++) {
                candidateScore[i] = pseudocosts.score(candidateIndex[i], candidateFraction[i]);
                if (pseudocosts.reliability(candidateIndex[i]) < RELIABILITY) {
                    candidateOrder.push(i);
                }
                else if (candidateScore[i] > bestScore) {
                    bestScore = candidateScore[i];
                    best = i;
                }
            }
            // Strong branching may use half the pivots of the rest of the
            // search plus a fixed allowance of work (pivots x cells), so a
            // large dense tableau gets proportionally fewer free pivots:
            // a flat 1000 cost seconds on Vendor Selection (1691x1641).
            const strongBudget = 0.5 * (tableau.pivotCount - strongPivots) +
                STRONG_WORK_ALLOWANCE / (tableau.height * tableau.width);
            if (n > 1 && candidateOrder.length > 0 && strongPivots < strongBudget) {
                // Most promising unreliable candidates first.
                candidateOrder.sort((i, j) => candidateScore[j] - candidateScore[i] || i - j);
                const nodeSnapshot = takeSnapshot();
                let sinceImprovement = 0;
                let tried = 0;
                for (let k = 0; k < candidateOrder.length; k++) {
                    if (tried >= MAX_STRONG_CANDIDATES || sinceImprovement >= LOOKAHEAD)
                        break;
                    if (strongPivots >= strongBudget)
                        break;
                    const i = candidateOrder[k];
                    const varIndex = candidateIndex[i];
                    const value = candidateValue[i];
                    const f = candidateFraction[i];
                    tried++;
                    const downGain = strongBranchGain(createCut$2("max", varIndex, Math.floor(value)), nodeEvaluation);
                    tableau.loadSnapshot(nodeSnapshot);
                    const upGain = strongBranchGain(createCut$2("min", varIndex, Math.ceil(value)), nodeEvaluation);
                    tableau.loadSnapshot(nodeSnapshot);
                    pseudocosts.record(varIndex, false, f, downGain);
                    pseudocosts.record(varIndex, true, 1 - f, upGain);
                    if (downGain === Infinity && upGain === Infinity) {
                        releaseSnapshot(nodeSnapshot);
                        return null;
                    }
                    const score = productScore(downGain, upGain);
                    if (score > bestScore) {
                        bestScore = score;
                        best = i;
                        chosenDownInfeasible = downGain === Infinity;
                        chosenUpInfeasible = upGain === Infinity;
                        sinceImprovement = 0;
                    }
                    else {
                        sinceImprovement++;
                    }
                }
                releaseSnapshot(nodeSnapshot);
                tableau.feasible = true;
                tableau.evaluation = nodeEvaluation;
            }
            else {
                for (let k = 0; k < candidateOrder.length; k++) {
                    const i = candidateOrder[k];
                    if (candidateScore[i] > bestScore) {
                        bestScore = candidateScore[i];
                        best = i;
                    }
                }
            }
            return { varIndex: candidateIndex[best], value: candidateValue[best] };
        };
        // Reduced-cost fixing: at an optimal node LP every nonbasic column c
        // has reduced cost d_c <= 0, and raising its stored variable s_c by t
        // raises the node bound by at least |d_c| t. Once an incumbent
        // exists, any s_c whose move by k units already cannot improve on it
        // is limited to k - 1 for this subtree. Nonbasic variables sit at
        // s = 0, so only their range changes (no tableau update), and the LP
        // stays optimal. Dives and snapshot-resumed siblings inherit the
        // fixings; nodes re-solved from the root do not, which is weaker but
        // still valid.
        const fixByReducedCost = (nodeEvaluation) => {
            const matrix = tableau.matrix;
            const lastColumn = tableau.width - 1;
            const precision = tableau.precision;
            for (let c = 1; c <= lastColumn; c++) {
                const d = matrix[c];
                if (d >= -precision)
                    continue;
                const v = tableau.varIndexByCol[c];
                const variable = tableau.variablesPerIndex[v];
                if ((variable === null || variable === void 0 ? void 0 : variable.isInteger) !== true || tableau.unrestrictedVars[v] === true)
                    continue;
                // The stored variable is integral only with an integer offset.
                if (!Number.isInteger(tableau.boundOffset[v]))
                    continue;
                const range = rangeOf(tableau, v);
                if (range <= precision)
                    continue;
                // Largest integer move k that might still improve.
                let keep = 0;
                const limit = Math.min(range, 1e9);
                while (keep + 1 <= limit && !cannotImprove(nodeEvaluation - d * (keep + 1))) {
                    keep++;
                    if (keep > 64) {
                        keep = limit;
                        break;
                    }
                }
                if (keep >= range)
                    continue;
                const offset = tableau.boundOffset[v];
                if (tableau.boundSign[v] === 1) {
                    setVariableBounds(tableau, v, lowerBoundOf(tableau, v), offset + keep);
                }
                else {
                    setVariableBounds(tableau, v, offset - keep, upperBoundOf(tableau, v));
                }
            }
        };
        // Root cutting planes: up to ROOT_CUT_ROUNDS rounds of Gomory
        // mixed-integer cuts from the optimal root tableau, re-optimized by
        // dual simplex, until the bound stops moving; then cuts that ended
        // up slack are deleted. They are added before the root is saved, so
        // every node inherits them. Total cuts are capped at the original
        // row count. More rounds tighten further but enlarge every node's
        // tableau; 3 had the best shifted geometric mean over MIPLIB 3
        // (10 rounds lost gt2 entirely).
        const ROOT_CUT_ROUNDS = 3;
        const ROOT_CUT_MIN_GAIN = 1e-4;
        // options.aggressiveRootCuts: probe for many rounds, aging out slack
        // cuts each round, and keep the result even when it is not integral.
        const aggressiveRootCuts = tableau.model.aggressiveRootCuts;
        const PROBE_ROUNDS = aggressiveRootCuts ? 40 : ROOT_CUT_ROUNDS;
        const PROBE_STALL = 3;
        /**
         * Cut rounds from the current tableau. Returns false if a re-solve
         * came back infeasible (the cuts are valid, so the MIP is infeasible).
         */
        const runCutRounds = (firstCutRow, relaxNoise, rounds = ROOT_CUT_ROUNDS, age = false) => {
            const cutBudget = firstCutRow - 1;
            let total = 0;
            let stalled = 0;
            for (let round = 0; round < rounds && total < cutBudget; round++) {
                if (age)
                    total = tableau.height - firstCutRow;
                const before = tableau.evaluation;
                const perRound = Math.min(cutBudget - total, Math.max(10, cutBudget >> 2));
                let added = addGomoryCuts(tableau, perRound, relaxNoise);
                if (originalRows !== null && total + added < cutBudget) {
                    added += addMirCuts(tableau, originalRows, Math.min(cutBudget - total - added, perRound));
                }
                if (added === 0)
                    break;
                total += added;
                tableau.simplex();
                if (!tableau.feasible)
                    return false;
                const gain = tableau.evaluation - before;
                if (age) {
                    if (tableau.isIntegral())
                        break;
                    removeSlackCuts(tableau, firstCutRow);
                    if (gain < ROOT_CUT_MIN_GAIN * Math.max(1, Math.abs(tableau.evaluation))) {
                        if (++stalled >= PROBE_STALL)
                            break;
                    }
                    else {
                        stalled = 0;
                    }
                    continue;
                }
                if (gain < ROOT_CUT_MIN_GAIN * Math.max(1, Math.abs(tableau.evaluation)))
                    break;
            }
            return true;
        };
        const addRootCuts = () => {
            const firstCutRow = tableau.height;
            const rootEvaluation = tableau.evaluation;
            const beforeCuts = takeSnapshot();
            takeRangeRejections();
            if (!runCutRounds(firstCutRow, false)) {
                releaseSnapshot(beforeCuts);
                return;
            }
            // Probe: Gomory cuts with noise-sized coefficients relaxed away
            // (instead of the whole cut being rejected for its coefficient
            // range) are far more numerous. On most models the extra rows
            // cost more per node than their bound gain saves, and nothing
            // measured at the root predicts which. The one clear case is
            // when they make the root LP integral, which solves the problem
            // outright (MIPLIB mod010: 753 nodes -> 1). So when the plain
            // pass rejected more cuts than it kept (mod010: 80 against 2;
            // where most survive the retry is pure overhead), try again from
            // the root with the relaxed ones and keep that only if it closes
            // the problem; otherwise
            // restore the plain result exactly, pivot count included (the
            // search budgets strong branching and snapshots from it).
            const lostMostCuts = takeRangeRejections() > tableau.height - firstCutRow;
            if ((lostMostCuts || aggressiveRootCuts) && !tableau.isIntegral()) {
                const plain = takeSnapshot();
                const plainEvaluation = tableau.evaluation;
                const plainPivots = tableau.pivotCount;
                tableau.loadSnapshot(beforeCuts);
                tableau.feasible = true;
                tableau.evaluation = rootEvaluation;
                const feasible = runCutRounds(firstCutRow, true, PROBE_ROUNDS, aggressiveRootCuts);
                if (!feasible || tableau.isIntegral() || aggressiveRootCuts) {
                    if (feasible && !tableau.isIntegral()) {
                        removeSlackCuts(tableau, firstCutRow);
                    }
                    releaseSnapshot(plain);
                    releaseSnapshot(beforeCuts);
                    return;
                }
                tableau.loadSnapshot(plain);
                tableau.feasible = true;
                tableau.evaluation = plainEvaluation;
                tableau.pivotCount = plainPivots;
                releaseSnapshot(plain);
            }
            // Cut rows are dense and make every later pivot costlier. With an
            // integral objective, cuts that leave the rounded bound where it
            // was cannot prune anything the root bound could not, so they are
            // dropped (Vendor Selection: 1482.33 -> 1482.79, both round to
            // 1483). A small relative gain alone is no reason to drop them:
            // on Monster II it is what closes the problem at the root.
            const roundedUp = (bound) => {
                const slack = 1e-6 * Math.max(1, Math.abs(bound));
                return Math.ceil((bound - slack) / objectiveStep) * objectiveStep;
            };
            if (objectiveIsIntegral && roundedUp(tableau.evaluation) <= roundedUp(rootEvaluation)) {
                tableau.loadSnapshot(beforeCuts);
                tableau.feasible = true;
                tableau.evaluation = rootEvaluation;
            }
            else {
                removeSlackCuts(tableau, firstCutRow);
            }
            releaseSnapshot(beforeCuts);
        };
        while ((diveBranch !== null || !branches.isEmpty() || recentSiblings.length > 0) &&
            toleranceFlag === true &&
            (!hasTimeout || Date.now() < terminalTime)) {
            if ((_h = tableau.model) === null || _h === void 0 ? void 0 : _h.isMinimization) {
                acceptableThreshold = tableau.bestPossibleEval * (1 + tolerance);
            }
            else {
                acceptableThreshold = tableau.bestPossibleEval * (1 - tolerance);
            }
            if (tolerance > 0) {
                if (bestEvaluation < acceptableThreshold) {
                    toleranceFlag = false;
                }
            }
            let activeBranch;
            if (diveBranch !== null) {
                activeBranch = diveBranch;
                const pivotsBefore = tableau.pivotCount;
                applyCutInPlace(tableau, diveCut);
                nodePivotAverage = ema(nodePivotAverage, tableau.pivotCount - pivotsBefore);
                diveBranch = null;
                diveCut = null;
            }
            else {
                const selected = selectNode();
                if (selected === undefined)
                    break;
                activeBranch = selected;
                activeBranch.done = true;
                const parentSnapshot = activeBranch.parentSnapshot;
                if (parentSnapshot) {
                    snapshotBytes -= parentSnapshot.matrix.byteLength;
                    activeBranch.parentSnapshot = null;
                }
                if (cannotImprove(activeBranch.relaxedEvaluation)) {
                    if (parentSnapshot)
                        releaseSnapshot(parentSnapshot);
                    continue;
                }
                const pivotsBefore = tableau.pivotCount;
                if (parentSnapshot) {
                    tableau.loadSnapshot(parentSnapshot);
                    releaseSnapshot(parentSnapshot);
                    applyCutInPlace(tableau, activeBranch.lastCut);
                    const cells = tableau.height * tableau.width;
                    // snapshot taken at push + loaded now, then the in-place solve
                    snapshotRouteWork = ema(snapshotRouteWork, 2 * COPY_COST * cells + (tableau.pivotCount - pivotsBefore) * cells);
                }
                else {
                    applyCuts(tableau, activeBranch.cuts);
                    if (activeBranch.cuts.length > 0) {
                        const cells = tableau.height * tableau.width;
                        restoreWorkPerCut = ema(restoreWorkPerCut, (COPY_COST * cells + (tableau.pivotCount - pivotsBefore) * cells) /
                            activeBranch.cuts.length);
                    }
                }
            }
            const cuts = activeBranch.cuts;
            iterations++;
            if (tableau.feasible === false) {
                continue;
            }
            if (iterations === 1 && strongBranching && hasObjective) {
                addRootCuts();
                // addRootCuts re-solves, so re-read feasibility (TS narrowed it).
                if (tableau.feasible === false)
                    continue;
            }
            const evaluation = tableau.evaluation;
            const branchedOn = activeBranch.lastCut;
            if (branchedOn !== undefined && activeBranch.branchFractionality !== undefined) {
                const f = activeBranch.branchFractionality;
                const up = branchedOn.type === "min";
                pseudocosts.record(branchedOn.varIndex, up, up ? 1 - f : f, evaluation - activeBranch.relaxedEvaluation);
            }
            if (evaluation > bestEvaluation) {
                continue;
            }
            if (objectiveIsIntegral && cannotImprove(evaluation)) {
                continue;
            }
            if (evaluation === bestEvaluation) {
                let isCurrentEvaluationWorse = true;
                for (let o = 0; o < nOptionalObjectives; o += 1) {
                    const currentCost = optionalObjectives[o].reducedCosts[0];
                    const bestCost = bestOptionalObjectivesEvaluations[o];
                    if (currentCost > bestCost) {
                        break;
                    }
                    else if (currentCost < bestCost) {
                        isCurrentEvaluationWorse = false;
                        break;
                    }
                }
                if (isCurrentEvaluationWorse) {
                    continue;
                }
            }
            if (tableau.isIntegral() === true) {
                tableau.__isIntegral = true;
                if (iterations === 1) {
                    tableau.branchAndCutIterations = iterations;
                    return;
                }
                bestBranch = activeBranch;
                // Keep the incumbent's tableau: re-solving its cuts from the
                // root can stop at another optimal vertex that is not integral.
                bestSnapshot = tableau.snapshot();
                bestEvaluation = evaluation;
                if (guidedDive) {
                    const integerVariables = tableau.model.integerVariables;
                    if (incumbentValues === null ||
                        incumbentValues.length <= tableau.lastElementIndex) {
                        incumbentValues = new Float64Array(tableau.lastElementIndex + 1);
                    }
                    for (let i = 0; i < integerVariables.length; i++) {
                        const index = integerVariables[i].index;
                        incumbentValues[index] = Math.round(actualValue(tableau, index));
                    }
                }
                for (let oCopy = 0; oCopy < nOptionalObjectives; oCopy += 1) {
                    bestOptionalObjectivesEvaluations[oCopy] =
                        optionalObjectives[oCopy].reducedCosts[0];
                }
                if ((_j = tableau.model) === null || _j === void 0 ? void 0 : _j.keep_solutions) {
                    const nowSolution = tableau.model.tableau.getSolution();
                    const store = nowSolution.generateSolutionSet();
                    store.result = nowSolution.evaluation;
                    if (!tableau.model.solutions) {
                        tableau.model.solutions = [];
                    }
                    tableau.model.solutions.push(store);
                }
            }
            else {
                if (iterations === 1) {
                    tableau.save();
                }
                if (strongBranching && bestEvaluation < Infinity) {
                    fixByReducedCost(evaluation);
                }
                const choice = selectBranchVariable(evaluation);
                if (choice === null) {
                    // Strong branching proved both children of every
                    // candidate's best split infeasible: prune this node.
                    continue;
                }
                const varIndex = choice.varIndex;
                const varValue = choice.value;
                const cutsHigh = [];
                const cutsLow = [];
                const nCuts = cuts.length;
                for (let c = 0; c < nCuts; c += 1) {
                    const cut = cuts[c];
                    if (cut.varIndex === varIndex) {
                        if (cut.type === "min") {
                            cutsLow.push(cut);
                        }
                        else {
                            cutsHigh.push(cut);
                        }
                    }
                    else {
                        cutsHigh.push(cut);
                        cutsLow.push(cut);
                    }
                }
                const cutHigh = createCut$2("min", varIndex, Math.ceil(varValue));
                cutsHigh.push(cutHigh);
                const cutLow = createCut$2("max", varIndex, Math.floor(varValue));
                cutsLow.push(cutLow);
                const branchHigh = createBranch$2(evaluation, cutsHigh);
                branchHigh.lastCut = cutHigh;
                branchHigh.branchFractionality = varValue - Math.floor(varValue);
                const branchLow = createBranch$2(evaluation, cutsLow);
                branchLow.lastCut = cutLow;
                branchLow.branchFractionality = branchHigh.branchFractionality;
                // Dive toward the nearer integer; queue the sibling.
                let sibling;
                if (chosenDownInfeasible || chosenUpInfeasible) {
                    // Strong branching already proved the other child
                    // infeasible: create only the feasible one.
                    diveBranch = chosenDownInfeasible ? branchHigh : branchLow;
                    diveCut = chosenDownInfeasible ? cutHigh : cutLow;
                    continue;
                }
                // Guided diving: with an incumbent, dive toward its value of the
                // branching variable; otherwise toward the nearer integer.
                const diveUp = incumbentValues !== null && varIndex < incumbentValues.length
                    ? incumbentValues[varIndex] > varValue
                    : varValue - Math.floor(varValue) >= 0.5;
                if (diveUp) {
                    diveBranch = branchHigh;
                    diveCut = cutHigh;
                    sibling = branchLow;
                }
                else {
                    diveBranch = branchLow;
                    diveCut = cutLow;
                    sibling = branchHigh;
                }
                if (useSnapshots &&
                    snapshotBytes < SNAPSHOT_BUDGET_BYTES &&
                    shouldSnapshot(sibling.cuts.length)) {
                    const parentSnapshot = takeSnapshot();
                    snapshotBytes += parentSnapshot.matrix.byteLength;
                    sibling.parentSnapshot = parentSnapshot;
                }
                branches.push(sibling);
                recentSiblings.push(sibling);
            }
        }
        if (bestSnapshot !== null) {
            tableau.loadSnapshot(bestSnapshot);
            tableau.feasible = true;
            tableau.evaluation = bestEvaluation;
        }
        else if (bestBranch !== null) {
            applyCuts(tableau, bestBranch.cuts);
        }
        tableau.branchAndCutIterations = iterations;
    };
    return { applyCuts, branchAndCut };
}

/**
 * Optimized cycle detector using hash-based O(1) lookup.
 * The original checkForCycles was O(n²) - comparing every pair against all others.
 * This version uses a Map to track where each (leaving,entering) pair occurred,
 * making duplicate detection O(1) average case.
 */
/**
 * Detects pivot cycles using hash-based O(1) lookups.
 *
 * Tracks all (leaving, entering) pairs seen during simplex pivots.
 * When a duplicate pair is detected, verifies whether the sequence
 * after the first occurrence repeats, confirming a cycle.
 */
class CycleDetector {
    constructor() {
        this.pairs = [];
        this.positions = new Map();
    }
    /**
     * Record a pivot and check for cycles.
     * @param leaving - Variable index leaving the basis.
     * @param entering - Variable index entering the basis.
     * @returns [startPosition, cycleLength] if cycle detected, empty array otherwise.
     */
    add(leaving, entering) {
        const key = `${leaving}_${entering}`;
        const pos = this.pairs.length;
        this.pairs.push([leaving, entering]);
        const prevPositions = this.positions.get(key);
        if (prevPositions === undefined) {
            this.positions.set(key, [pos]);
            return [];
        }
        // Check if any previous occurrence starts a repeating cycle
        for (const startPos of prevPositions) {
            const cycleLength = pos - startPos;
            // Need at least cycleLength more elements to verify
            if (cycleLength > this.pairs.length - pos) {
                continue;
            }
            let cycleFound = true;
            for (let i = 1; i < cycleLength && startPos + cycleLength + i < this.pairs.length; i++) {
                const p1 = this.pairs[startPos + i];
                const p2 = this.pairs[startPos + cycleLength + i];
                if (p1[0] !== p2[0] || p1[1] !== p2[1]) {
                    cycleFound = false;
                    break;
                }
            }
            if (cycleFound) {
                return [startPos, cycleLength];
            }
        }
        prevPositions.push(pos);
        return [];
    }
}
/**
 * Run the full two-phase simplex algorithm.
 *
 * Phase 1 finds a basic feasible solution (or proves infeasibility).
 * Phase 2 optimizes the objective (or proves unboundedness).
 *
 * @returns The tableau instance for chaining.
 */
function simplex() {
    this.bounded = true;
    this.iterationLimited = false;
    this.phase1();
    if (this.iterationLimited) {
        // Stopped by dualIterationLimit: evaluation is the dual bound reached.
        this.setEvaluation();
        return this;
    }
    if (this.feasible === true) {
        this.phase2();
    }
    return this;
}
/**
 * Dual simplex algorithm for warm-starting after adding constraints.
 *
 * Use when: The current solution is dual feasible (reduced costs valid) but
 * may be primal infeasible (some RHS values negative). This is common after
 * adding bound constraints in branch-and-cut.
 *
 * Algorithm:
 * 1. Find a basic variable with negative value (leaving variable)
 * 2. Find entering variable using dual ratio test
 * 3. Pivot to restore primal feasibility
 * 4. Repeat until all basic variables are non-negative
 *
 * @returns Number of iterations, or -1 if dual infeasible
 */
function dualSimplex() {
    const matrix = this.matrix;
    const width = this.width;
    const rhsColumn = this.rhsColumn;
    const lastColumn = width - 1;
    const lastRow = this.height - 1;
    const precision = this.precision;
    const negPrecision = -precision;
    let iterations = 0;
    const maxIterations = 10000; // Safety limit
    while (iterations < maxIterations) {
        // Step 1: Find leaving variable (row with most negative RHS)
        let leavingRow = 0;
        let minRHS = negPrecision;
        for (let r = 1; r <= lastRow; r++) {
            const rhsValue = matrix[r * width + rhsColumn];
            if (rhsValue < minRHS) {
                minRHS = rhsValue;
                leavingRow = r;
            }
        }
        // If no negative RHS, we're primal feasible - done!
        if (leavingRow === 0) {
            this.feasible = true;
            this.setEvaluation();
            return iterations;
        }
        // Step 2: Find entering variable using dual ratio test
        // For each non-basic variable j with a_ij < 0 (negative coefficient in leaving row),
        // compute ratio = reduced_cost[j] / |a_ij|
        // Choose the one with minimum ratio (to maintain dual feasibility)
        let enteringColumn = 0;
        let minRatio = Infinity;
        const leavingRowOffset = leavingRow * width;
        for (let c = 1; c <= lastColumn; c++) {
            const coefficient = matrix[leavingRowOffset + c];
            // Only consider columns with negative coefficient in leaving row
            if (coefficient < negPrecision) {
                // Reduced cost is in row 0 (cost row)
                const reducedCost = matrix[c];
                // For minimization, reduced costs should be >= 0 for optimality
                // Ratio test: reducedCost / |coefficient|
                if (reducedCost >= negPrecision) {
                    const ratio = reducedCost / -coefficient;
                    if (ratio < minRatio) {
                        minRatio = ratio;
                        enteringColumn = c;
                    }
                }
            }
        }
        // If no entering column found, the problem is dual infeasible (primal unbounded)
        if (enteringColumn === 0) {
            this.feasible = false;
            return -1;
        }
        // Step 3: Pivot
        this.pivot(leavingRow, enteringColumn);
        iterations++;
    }
    // Hit iteration limit - something went wrong
    this.feasible = false;
    return iterations;
}
/**
 * Phase 1: Find an initial basic feasible solution.
 *
 * Pivots to eliminate negative RHS values (infeasible basic variables).
 * Uses max-quotient rule for fast convergence, with anti-cycling fallback
 * to Bland's rule if degenerate stalling is detected.
 *
 * @returns Number of pivot iterations performed.
 */
function phase1() {
    // The fast loop picks the entering column by the dual ratio test, so it is
    // a genuine dual simplex only from a dual-feasible basis (the usual case
    // after branch-and-cut adds bound rows to an optimal tableau). From any
    // other basis it is a heuristic: usually quick, but it can wander, cycle,
    // or falsely report infeasibility. So on a cold start, run it from a
    // saved state and, if it fails, restore and use the primal phase 1.
    if (isDualFeasible(this)) {
        return phase1Fast.call(this, true);
    }
    const start = this.snapshot();
    const iterations = phase1Fast.call(this, false);
    if (iterations >= 0) {
        return iterations;
    }
    this.loadSnapshot(start);
    return phase1Robust.call(this);
}
/**
 * Fast phase 1 loop (most-negative row, dual ratio test column).
 *
 * @param robustFallback - On stall or an infeasibility verdict, finish with
 *   phase1Robust from the current basis (valid when the start was dual
 *   feasible). When false, return -1 instead so the caller can restore.
 * @returns Number of pivot iterations, or -1 if it failed without fallback.
 */
function phase1Fast(robustFallback) {
    const hasBounds = this.hasBounds;
    const debugCheckForCycles = this.model.checkForCycles;
    const cycleDetector = debugCheckForCycles ? new CycleDetector() : null;
    const matrix = this.matrix;
    const width = this.width;
    const rhsColumn = this.rhsColumn;
    const lastColumn = this.width - 1;
    const lastRow = this.height - 1;
    const precision = this.precision;
    const negPrecision = -precision;
    // Cache arrays for faster access in hot loops
    const unrestrictedVars = this.unrestrictedVars;
    const varIndexByRow = this.varIndexByRow;
    const varIndexByCol = this.varIndexByCol;
    // Most models have no unrestricted variables: skip the lookup per row.
    let hasUnrestricted = false;
    for (const key in unrestrictedVars) {
        if (unrestrictedVars[key] === true) {
            hasUnrestricted = true;
            break;
        }
    }
    // Anti-cycling: on degenerate problems, the max-quotient pivot rule
    // can oscillate, corrupting the matrix. We detect stalling early
    // (after SAVE_THRESHOLD iterations without RHS improvement) and save
    // the matrix state. If still stuck after maxQuotientLimit iterations,
    // we restore the clean matrix and switch to Bland's rule. The lazy
    // save avoids the copy cost on the vast majority of phase1 calls
    // that converge quickly.
    const feasTol = Math.max(precision, PRIMAL_FEAS_TOL);
    const SAVE_THRESHOLD = 10;
    const maxQuotientLimit = Math.max(lastRow, lastColumn);
    const DUAL_MAX_FACTOR = 4;
    const dualWindow = Math.max(50, lastRow);
    let windowObjective = matrix[rhsColumn];
    let objectiveMoving = robustFallback;
    let iterations = 0;
    let initialRHS = -Infinity;
    let savedMatrix = null;
    let savedVarIndexByRow = null;
    let savedVarIndexByCol = null;
    let savedRowByVarIndex = null;
    let savedColByVarIndex = null;
    let savedBounds = null;
    const iterationLimit = robustFallback ? this.dualIterationLimit : 0;
    while (true) {
        if (iterationLimit > 0 && iterations >= iterationLimit) {
            // Caller only needs a bound (strong branching): from a
            // dual-feasible start the current objective is a valid one.
            this.feasible = true;
            this.iterationLimited = true;
            return iterations;
        }
        // Find leaving row (most negative RHS among restricted basic vars).
        // Unrestricted variables can validly have negative values, so rows
        // where the basic variable is unrestricted are not infeasible.
        let leavingRowIndex = 0;
        // Rows within PRIMAL_FEAS_TOL count as feasible: the Harris ratio
        // tests let basic variables overshoot their bounds by that much.
        let rhsValue = -feasTol;
        let leavesAboveRange = false;
        const rowRanges = this.boundRange;
        const nRowRanges = rowRanges.length;
        for (let r = 1; r <= lastRow; r++) {
            const basicIndex = varIndexByRow[r];
            if (hasUnrestricted && unrestrictedVars[basicIndex] === true)
                continue;
            const value = matrix[r * width + rhsColumn];
            if (value < rhsValue) {
                rhsValue = value;
                leavingRowIndex = r;
                leavesAboveRange = false;
            }
            if (hasBounds) {
                // A basic variable above its range is as infeasible as one below zero.
                const range = basicIndex < nRowRanges ? rowRanges[basicIndex] : Infinity;
                const excess = range - value;
                if (excess < rhsValue) {
                    rhsValue = excess;
                    leavingRowIndex = r;
                    leavesAboveRange = true;
                }
            }
        }
        if (leavingRowIndex === 0) {
            this.feasible = true;
            return iterations;
        }
        if (leavesAboveRange) {
            // Complement the basic variable: the excess becomes a negative rhs.
            flipRowToUpper(this, leavingRowIndex);
        }
        // Detect non-convergence and apply anti-cycling: stalled while the
        // worst rhs is no better than the first. From a dual-feasible start
        // this loop is a dual simplex, whose objective moves monotonically,
        // so the budget is extended while the objective keeps moving (qnet1
        // climbs to its optimum for ~2000 pivots while the worst rhs
        // wanders). A degenerate run whose objective is stuck (brandy) still
        // gives up on the original budget, before its pivots blow up.
        if (robustFallback && iterations > 0 && iterations % dualWindow === 0) {
            const objective = matrix[rhsColumn];
            // The dual objective only rises; a run that merely oscillates
            // (the minimum-pivot fallback can give up dual feasibility) must
            // not count as progress, or it would keep the extended budget.
            objectiveMoving = objective > windowObjective + 1e-7 * Math.max(1, Math.abs(objective));
            if (objective > windowObjective)
                windowObjective = objective;
        }
        const stalledNow = iterations > 0 && rhsValue <= initialRHS;
        const giveUp = iterations >= maxQuotientLimit &&
            (!objectiveMoving || iterations >= DUAL_MAX_FACTOR * maxQuotientLimit);
        if (stalledNow) {
            if (iterations >= SAVE_THRESHOLD && savedMatrix === null) {
                // Stalling detected: save matrix for potential rollback
                savedMatrix = matrix.slice();
                savedVarIndexByRow = varIndexByRow.slice();
                savedVarIndexByCol = varIndexByCol.slice();
                savedRowByVarIndex = this.rowByVarIndex.slice();
                savedColByVarIndex = this.colByVarIndex.slice();
                savedBounds = captureBounds(this);
            }
            if (giveUp) {
                if (!robustFallback) {
                    return -1;
                }
                // Still stuck after generous budget: restore the pre-stall
                // matrix and finish with the primal-monotone phase 1, which
                // cannot cycle the way this dual-style loop can.
                if (savedMatrix) {
                    restoreBounds(this, savedBounds);
                    matrix.set(savedMatrix);
                    for (let i = 0; i < savedVarIndexByRow.length; i++) {
                        varIndexByRow[i] = savedVarIndexByRow[i];
                    }
                    for (let i = 0; i < savedVarIndexByCol.length; i++) {
                        varIndexByCol[i] = savedVarIndexByCol[i];
                    }
                    for (let i = 0; i < savedRowByVarIndex.length; i++) {
                        this.rowByVarIndex[i] = savedRowByVarIndex[i];
                    }
                    for (let i = 0; i < savedColByVarIndex.length; i++) {
                        this.colByVarIndex[i] = savedColByVarIndex[i];
                    }
                }
                return iterations + phase1Robust.call(this);
            }
        }
        if (iterations === 0) {
            initialRHS = rhsValue;
        }
        // Find entering column.
        // Prefer columns with negative coefficient in leaving row (these directly
        // fix the infeasibility by making RHS positive after pivot).
        // Only fall back to unrestricted variables with positive coefficient when
        // no negative coefficient column exists - this "swaps" the infeasibility
        // to an unrestricted variable (which is allowed to be negative).
        let enteringColumn = 0;
        const leavingRowOffset = leavingRowIndex * width;
        if (robustFallback) {
            // Dual-feasible start: a genuine dual simplex, so use the Harris
            // two-pass dual ratio test (Harris 1973; Koberstein 2005, ch. 6).
            // Pass 1 bounds the dual step over every candidate, letting
            // reduced costs overshoot zero by at most DUAL_FEAS_TOL; pass 2
            // takes the largest pivot within that step. The textbook
            // min-ratio rule took whichever entry gave the smallest ratio,
            // however tiny, and blew the tableau up (MIPLIB blend2 nodes
            // reached rhs ~ -1e6 and then reported infeasible).
            let maxStep = Infinity;
            let rowMax = 0;
            // Pass 1 keeps its candidates so pass 2 need not rescan the row.
            if (lastColumn >= ratioColumns.length) {
                ratioColumns = new Int32Array(lastColumn * 2);
                ratioPivots = new Float64Array(lastColumn * 2);
                ratioSlacks = new Float64Array(lastColumn * 2);
            }
            let nCandidates = 0;
            const ranges = this.boundRange;
            const nRanges = hasBounds ? ranges.length : 0;
            for (let c = 1; c <= lastColumn; c++) {
                const coefficient = matrix[leavingRowOffset + c];
                if (-coefficient > rowMax)
                    rowMax = -coefficient;
                if (coefficient >= -DUAL_PIVOT_TOL)
                    continue;
                if (hasBounds) {
                    const v = varIndexByCol[c];
                    if (v < nRanges && ranges[v] <= precision)
                        continue;
                }
                const reducedCost = matrix[c];
                const slack = reducedCost < 0 ? -reducedCost : 0;
                const step = (slack + DUAL_FEAS_TOL) / -coefficient;
                if (step < maxStep)
                    maxStep = step;
                ratioColumns[nCandidates] = c;
                ratioPivots[nCandidates] = -coefficient;
                ratioSlacks[nCandidates] = slack;
                nCandidates++;
            }
            let bestPivot = 0;
            for (let i = 0; i < nCandidates; i++) {
                const pivotSize = ratioPivots[i];
                if (pivotSize > bestPivot && ratioSlacks[i] / pivotSize <= maxStep) {
                    bestPivot = pivotSize;
                    enteringColumn = ratioColumns[i];
                }
            }
            const minPivot = Math.max(DUAL_MIN_PIVOT, DUAL_RELATIVE_MIN_PIVOT * rowMax);
            if (bestPivot < minPivot) {
                // Every candidate inside the Harris bound is tiny (blend2
                // pivoted on -2e-7 and the tableau lost all consistency).
                // Take the smallest-ratio candidate that is large enough,
                // accepting a small dual infeasibility; phase 2 removes it.
                let minRatio = Infinity;
                for (let c = 1; c <= lastColumn; c++) {
                    const coefficient = matrix[leavingRowOffset + c];
                    if (coefficient > -minPivot)
                        continue;
                    if (hasBounds && rangeOf(this, varIndexByCol[c]) <= precision)
                        continue;
                    const reducedCost = matrix[c];
                    const ratio = (reducedCost < 0 ? -reducedCost : 0) / -coefficient;
                    if (ratio < minRatio) {
                        minRatio = ratio;
                        enteringColumn = c;
                    }
                }
            }
            // Fallback: unrestricted with non-zero coefficient
            if (enteringColumn === 0) {
                for (let c = 1; c <= lastColumn; c++) {
                    const coefficient = matrix[leavingRowOffset + c];
                    if (unrestrictedVars[varIndexByCol[c]] === true &&
                        (coefficient < negPrecision || coefficient > precision)) {
                        enteringColumn = c;
                        break;
                    }
                }
            }
        }
        else {
            // Max-quotient rule: faster in practice but can oscillate on
            // degenerate problems.
            // First pass: negative coefficients only
            let maxQuotient = -Infinity;
            for (let c = 1; c <= lastColumn; c++) {
                const coefficient = matrix[leavingRowOffset + c];
                if (coefficient < negPrecision) {
                    if (hasBounds && rangeOf(this, varIndexByCol[c]) <= precision)
                        continue;
                    const quotient = -matrix[c] / coefficient;
                    if (maxQuotient < quotient) {
                        maxQuotient = quotient;
                        enteringColumn = c;
                    }
                }
            }
            // Fallback: unrestricted with non-zero coefficient
            if (enteringColumn === 0) {
                for (let c = 1; c <= lastColumn; c++) {
                    const coefficient = matrix[leavingRowOffset + c];
                    if (unrestrictedVars[varIndexByCol[c]] === true &&
                        (coefficient < negPrecision || coefficient > precision)) {
                        enteringColumn = c;
                        break;
                    }
                }
            }
        }
        if (enteringColumn === 0) {
            // The row looks unfixable, but entries within precision of zero
            // were ignored. Confirm with the primal phase 1 before declaring
            // the problem infeasible.
            if (!robustFallback) {
                return -1;
            }
            return iterations + phase1Robust.call(this);
        }
        if (cycleDetector) {
            const cycleData = cycleDetector.add(varIndexByRow[leavingRowIndex], varIndexByCol[enteringColumn]);
            if (cycleData.length > 0) {
                this.model.messages.push("Cycle in phase 1");
                this.model.messages.push("Start :" + cycleData[0]);
                this.model.messages.push("Length :" + cycleData[1]);
                this.feasible = false;
                return iterations;
            }
        }
        this.pivot(leavingRowIndex, enteringColumn);
        iterations += 1;
    }
}
/**
 * Check whether the current basis is dual feasible: no nonbasic column has a
 * reduced cost that phase 2 would treat as improving.
 */
function isDualFeasible(tableau) {
    const matrix = tableau.matrix;
    const lastColumn = tableau.width - 1;
    const precision = tableau.precision;
    const unrestrictedVars = tableau.unrestrictedVars;
    const varIndexByCol = tableau.varIndexByCol;
    const hasBounds = tableau.hasBounds;
    for (let c = 1; c <= lastColumn; c++) {
        const reducedCost = matrix[c];
        if (hasBounds && rangeOf(tableau, varIndexByCol[c]) <= precision)
            continue;
        if (reducedCost > precision)
            return false;
        if (reducedCost < -precision && unrestrictedVars[varIndexByCol[c]] === true) {
            return false;
        }
    }
    return true;
}
/**
 * Robust phase 1: minimize the sum of primal infeasibilities.
 *
 * Textbook composite phase 1 (Chvátal ch. 8; Maros ch. 9). Unlike the fast
 * dual-style loop in `phase1`, every pivot is primal-monotone: rows that are
 * feasible stay feasible (ratio test over them) and infeasible rows only
 * move toward zero, so the total infeasibility never increases. A
 * dual-feasible basis is not required, which makes this safe as a fallback
 * from any basis. Bland's rule is used on degenerate stalls so it terminates.
 *
 * Infeasibility is only declared when no column can reduce the
 * infeasibility sum, which is a proof (Farkas) rather than a heuristic.
 *
 * Convention: basic value x_B(r) = rhs(r) - a(r,c) * t when the nonbasic in
 * column c moves by t.
 *
 * @returns Number of pivot iterations performed.
 */
function phase1Robust() {
    const matrix = this.matrix;
    const width = this.width;
    const rhsColumn = this.rhsColumn;
    const lastColumn = width - 1;
    const lastRow = this.height - 1;
    const precision = this.precision;
    const unrestrictedVars = this.unrestrictedVars;
    const varIndexByRow = this.varIndexByRow;
    const varIndexByCol = this.varIndexByCol;
    // Pivot elements smaller than this are rejected to avoid blowing up the tableau.
    const PIVOT_TOL = 1e-9;
    const STALL_LIMIT = 50;
    const maxIterations = 50 * (lastRow + lastColumn) + 1000;
    const gradient = new Float64Array(width);
    const infeasibleRows = new Int32Array(lastRow + 1);
    const breakpointRows = new Int32Array(lastRow + 1);
    const breakpointRatios = new Float64Array(lastRow + 1);
    const order = [];
    let iterations = 0;
    let bestInfeasibility = Infinity;
    let stalled = 0;
    const hasBounds = this.hasBounds;
    // Rows within PRIMAL_FEAS_TOL count as feasible (see phase1Fast).
    const feasTol = Math.max(precision, PRIMAL_FEAS_TOL);
    while (iterations < maxIterations) {
        let nInfeasible = 0;
        let infeasibility = 0;
        for (let r = 1; r <= lastRow; r++) {
            if (unrestrictedVars[varIndexByRow[r]] === true)
                continue;
            if (hasBounds &&
                matrix[r * width + rhsColumn] > rangeOf(this, varIndexByRow[r]) + feasTol) {
                // Above its range: complement so the excess reads as a negative rhs.
                flipRowToUpper(this, r);
            }
            const value = matrix[r * width + rhsColumn];
            if (value < -feasTol) {
                infeasibleRows[nInfeasible++] = r;
                infeasibility -= value;
            }
        }
        if (nInfeasible === 0) {
            this.feasible = true;
            return iterations;
        }
        if (infeasibility < bestInfeasibility * (1 - 1e-12)) {
            bestInfeasibility = infeasibility;
            stalled = 0;
        }
        else {
            stalled++;
        }
        const useBland = stalled >= STALL_LIMIT;
        // gradient[c] = d(sum of infeasible x_B)/dt for column c moving up
        gradient.fill(0);
        for (let i = 0; i < nInfeasible; i++) {
            const rowOffset = infeasibleRows[i] * width;
            for (let c = 1; c <= lastColumn; c++) {
                gradient[c] -= matrix[rowOffset + c];
            }
        }
        // Pricing: restricted nonbasics may only increase; unrestricted may move either way.
        let enteringColumn = 0;
        let direction = 1;
        let best = precision;
        for (let c = 1; c <= lastColumn; c++) {
            if (c === rhsColumn)
                continue;
            const g = gradient[c];
            let score = g;
            let dir = 1;
            if (hasBounds && rangeOf(this, varIndexByCol[c]) <= precision)
                continue;
            if (g < 0 && unrestrictedVars[varIndexByCol[c]] === true) {
                score = -g;
                dir = -1;
            }
            if (score > best) {
                enteringColumn = c;
                direction = dir;
                if (useBland)
                    break;
                best = score;
            }
        }
        if (enteringColumn === 0) {
            this.feasible = false;
            return iterations;
        }
        // Ratio test. Feasible restricted rows are hard blocks (they must not go
        // negative). Infeasible rows moving up are breakpoints: once one reaches
        // zero it stops contributing to the slope. The long step (Wolfe's
        // composite rule; Maros ch. 9) passes breakpoints while the slope stays
        // positive, so one pivot can repair many rows. On degenerate stalls,
        // fall back to the shortest step with Bland's tie-break.
        let leavingRow = 0;
        let hardRatio = Infinity;
        let hardRow = 0;
        let hardPivot = 0;
        let nBreakpoints = 0;
        for (let r = 1; r <= lastRow; r++) {
            if (unrestrictedVars[varIndexByRow[r]] === true)
                continue;
            const rowOffset = r * width;
            const a = direction * matrix[rowOffset + enteringColumn];
            const value = matrix[rowOffset + rhsColumn];
            if (hasBounds && a < -PIVOT_TOL) {
                // Rising rows stop at their range (feasible or not).
                rangeOf(this, varIndexByRow[r]);
            }
            if (value >= -precision) {
                if (a <= PIVOT_TOL)
                    continue;
                const ratio = (value > 0 ? value : 0) / a;
                if (ratio < hardRatio - 1e-12 ||
                    (ratio <= hardRatio + 1e-12 &&
                        (useBland ? varIndexByRow[r] < varIndexByRow[hardRow] : a > hardPivot))) {
                    hardRatio = ratio;
                    hardRow = r;
                    hardPivot = a;
                }
            }
            else if (a < -PIVOT_TOL) {
                breakpointRows[nBreakpoints] = r;
                breakpointRatios[nBreakpoints] = value / a;
                nBreakpoints++;
            }
        }
        if (hasBounds) {
            // Conservative step with bounds over every kind of block: rows
            // falling to zero (feasible a > 0, or infeasible a < 0 rising to
            // zero), rows rising to their range, and the entering variable's
            // own range (a bound flip). Harris two-pass so degenerate ties
            // never pick a tiny pivot; Bland's tie-break once stalled.
            const enteringRange = direction === 1 ? rangeOf(this, varIndexByCol[enteringColumn]) : Infinity;
            let maxStep = enteringRange;
            for (let r = 1; r <= lastRow; r++) {
                const rowVar = varIndexByRow[r];
                if (unrestrictedVars[rowVar] === true)
                    continue;
                const rowOffset = r * width;
                const a = direction * matrix[rowOffset + enteringColumn];
                const value = matrix[rowOffset + rhsColumn];
                if (a > PIVOT_TOL && value >= -precision) {
                    maxStep = Math.min(maxStep, (Math.max(value, 0) + precision) / a);
                }
                else if (a < -PIVOT_TOL) {
                    if (value < -precision)
                        maxStep = Math.min(maxStep, (value - precision) / a);
                    const range = rangeOf(this, rowVar);
                    if (range !== Infinity) {
                        maxStep = Math.min(maxStep, (Math.max(range - value, 0) + precision) / -a);
                    }
                }
            }
            let bestPivot = 0;
            let bestRatio = Infinity;
            let toUpper = false;
            leavingRow = 0;
            // Bland's tie-break ignores pivot size, so keep it off pivots that
            // are tiny relative to the column (they blow up the dense tableau).
            let columnMax = 0;
            if (useBland) {
                for (let r = 1; r <= lastRow; r++) {
                    const a = Math.abs(matrix[r * width + enteringColumn]);
                    if (a > columnMax)
                        columnMax = a;
                }
            }
            const blandMinPivot = Math.max(PIVOT_TOL, 1e-7 * columnMax);
            // If no Bland candidate passes the size gate, use the Harris choice.
            for (let pass = useBland ? 0 : 1; pass < 2 && leavingRow === 0; pass++) {
                const bland = pass === 0;
                for (let r = 1; r <= lastRow; r++) {
                    const rowVar = varIndexByRow[r];
                    if (unrestrictedVars[rowVar] === true)
                        continue;
                    const rowOffset = r * width;
                    const a = direction * matrix[rowOffset + enteringColumn];
                    const value = matrix[rowOffset + rhsColumn];
                    const consider = (ratio, size, upper) => {
                        const take = bland
                            ? size >= blandMinPivot &&
                                (ratio < bestRatio - 1e-12 ||
                                    (ratio <= bestRatio + 1e-12 &&
                                        (leavingRow === 0 || rowVar < varIndexByRow[leavingRow])))
                            : ratio <= maxStep && size > bestPivot;
                        if (take) {
                            bestRatio = ratio;
                            bestPivot = size;
                            leavingRow = r;
                            toUpper = upper;
                        }
                    };
                    if (a > PIVOT_TOL && value >= -precision) {
                        consider(Math.max(value, 0) / a, a, false);
                    }
                    else if (a < -PIVOT_TOL) {
                        if (value < -precision)
                            consider(value / a, -a, false);
                        const range = rangeOf(this, rowVar);
                        if (range !== Infinity && value >= -precision) {
                            consider(Math.max(range - value, 0) / -a, -a, true);
                        }
                    }
                }
            }
            if (enteringRange < (leavingRow === 0 ? Infinity : bestRatio)) {
                flipColumnToUpper(this, enteringColumn);
                iterations++;
                continue;
            }
            if (toUpper && leavingRow !== 0) {
                flipRowToUpper(this, leavingRow);
            }
        }
        else if (useBland) {
            let minRatio = hardRatio;
            leavingRow = hardRow;
            for (let i = 0; i < nBreakpoints; i++) {
                const ratio = breakpointRatios[i];
                const r = breakpointRows[i];
                if (ratio < minRatio - 1e-12 ||
                    (ratio <= minRatio + 1e-12 && varIndexByRow[r] < varIndexByRow[leavingRow])) {
                    minRatio = ratio;
                    leavingRow = r;
                }
            }
        }
        else {
            // Walk breakpoints before the hard block in increasing order.
            order.length = 0;
            for (let i = 0; i < nBreakpoints; i++) {
                if (breakpointRatios[i] < hardRatio)
                    order.push(i);
            }
            order.sort((i, j) => breakpointRatios[i] - breakpointRatios[j]);
            let slope = best;
            for (let k = 0; k < order.length; k++) {
                const r = breakpointRows[order[k]];
                leavingRow = r;
                slope += direction * matrix[r * width + enteringColumn];
                if (slope <= precision)
                    break;
            }
            if (hardRow !== 0 && (order.length === 0 || slope > precision)) {
                leavingRow = hardRow;
            }
        }
        if (leavingRow === 0) {
            // Gradient was driven by entries below PIVOT_TOL: no safe pivot.
            this.feasible = false;
            return iterations;
        }
        this.pivot(leavingRow, enteringColumn);
        iterations++;
    }
    this.feasible = false;
    return iterations;
}
/**
 * Phase 2: Optimize the objective function.
 *
 * Pivots to improve the objective by selecting entering variables with
 * positive reduced costs. Uses partial pricing on large problems (batched
 * column scanning) and falls back to Bland's rule on degenerate cycling.
 *
 * Handles hierarchical (multi-priority) objectives by checking optional
 * objective reduced costs when the primary objective is at optimality.
 *
 * @returns Number of pivot iterations performed.
 */
function phase2() {
    const hasBounds = this.hasBounds;
    const debugCheckForCycles = this.model.checkForCycles;
    const cycleDetector = debugCheckForCycles ? new CycleDetector() : null;
    const matrix = this.matrix;
    const width = this.width;
    const rhsColumn = this.rhsColumn;
    const lastColumn = this.width - 1;
    const lastRow = this.height - 1;
    const precision = this.precision;
    const negPrecision = -precision;
    const nOptionalObjectives = this.optionalObjectives.length;
    let optionalCostsColumns = null;
    // Cache arrays for faster access in hot loops
    const unrestrictedVars = this.unrestrictedVars;
    const varIndexByCol = this.varIndexByCol;
    const varIndexByRow = this.varIndexByRow;
    // Note: costRowIndex is always 0, so we access matrix[c] directly
    let iterations = 0;
    let reducedCost;
    let unrestricted;
    // Anti-cycling for phase 2: if the objective stalls (no meaningful
    // improvement over several hundred iterations), the simplex is
    // cycling through degenerate vertices. Switch to Bland's rule which
    // guarantees termination in exact arithmetic. In floating-point,
    // even Bland's can cycle indefinitely, so we also impose a limit:
    // if Bland's runs for lastRow iterations without improving the
    // objective, we accept the current solution as optimal.
    const PHASE2_WINDOW = 100;
    const PHASE2_STALE_LIMIT = 5; // consecutive stale windows before switching
    let useBland = false;
    let windowStartObj = matrix[rhsColumn];
    let staleWindows = 0;
    let blandStartIter = 0;
    let blandStartObj = 0;
    const blandBudget = Math.max(1000, 20 * (lastRow + lastColumn));
    // Partial pricing setup
    // Batch size: use configured value or auto-compute (sqrt of columns, min 100, max 500)
    const nColumns = lastColumn;
    const batchSize = this.pricingBatchSize > 0
        ? this.pricingBatchSize
        : Math.min(500, Math.max(100, Math.floor(Math.sqrt(nColumns))));
    // For small problems, just scan everything (no benefit from partial pricing)
    const usePartialPricing = nColumns > batchSize * 2;
    // Devex pricing (Harris 1973; Forrest and Goldfarb 1992): price columns
    // by d_j^2 / w_j, where w_j approximates the squared norm of column j's
    // edge direction relative to a reference framework. Dantzig's rule
    // (largest d_j) depends on how each column happens to be scaled and can
    // take many times more pivots. The dense tableau has the whole pivot row
    // at hand, so the weights update exactly as the method prescribes, in
    // O(width) per pivot. Optional objectives keep Dantzig pricing.
    const useDevex = nOptionalObjectives === 0;
    const devexWeights = useDevex ? new Float64Array(width).fill(1) : null;
    while (true) {
        if (nOptionalObjectives > 0) {
            optionalCostsColumns = [];
        }
        // Detect degenerate cycling: check every WINDOW iterations
        // whether the objective has made meaningful progress.
        if (!useBland && iterations > 0 && iterations % PHASE2_WINDOW === 0) {
            const currentObj = matrix[rhsColumn];
            const delta = Math.abs(currentObj - windowStartObj);
            const scale = Math.max(1, Math.abs(windowStartObj));
            if (delta / scale < 1e-10) {
                staleWindows++;
                if (staleWindows >= PHASE2_STALE_LIMIT) {
                    useBland = true;
                    blandStartIter = iterations;
                    blandStartObj = currentObj;
                }
            }
            else {
                staleWindows = 0;
            }
            windowStartObj = currentObj;
        }
        // Bland's termination: in floating-point arithmetic, Bland's rule
        // can cycle through degenerate bases indefinitely. If it hasn't
        // improved the objective after a generous budget, accept the current
        // solution (reduced costs are within floating-point noise of zero).
        // With Bland's rule on both entering and leaving choices it should
        // reach optimality or detect unboundedness well within the budget;
        // a short budget (it used to be lastRow pivots) gave up on
        // degenerate cycles and reported unbounded problems as optimal.
        if (useBland && iterations - blandStartIter > blandBudget) {
            const currentObj = matrix[rhsColumn];
            const delta = Math.abs(currentObj - blandStartObj);
            const scale = Math.max(1, Math.abs(blandStartObj));
            if (delta / scale < 1e-10) {
                this.setEvaluation();
                this.simplexIters += 1;
                return iterations;
            }
            // Objective did improve; reset the counter
            blandStartIter = iterations;
            blandStartObj = currentObj;
        }
        let enteringColumn = 0;
        let enteringValue = precision;
        let isReducedCostNegative = false;
        if (useBland) {
            // Bland's rule: pick first eligible column (smallest index)
            for (let c = 1; c <= lastColumn; c++) {
                reducedCost = matrix[c];
                if (hasBounds && rangeOf(this, varIndexByCol[c]) <= precision)
                    continue;
                unrestricted = unrestrictedVars[varIndexByCol[c]] === true;
                if (unrestricted && reducedCost < 0) {
                    enteringColumn = c;
                    enteringValue = -reducedCost;
                    isReducedCostNegative = true;
                    break;
                }
                if (reducedCost > precision) {
                    enteringColumn = c;
                    enteringValue = reducedCost;
                    isReducedCostNegative = false;
                    break;
                }
            }
        }
        else if (devexWeights !== null) {
            let bestScore = 0;
            for (let c = 1; c <= lastColumn; c++) {
                reducedCost = matrix[c];
                let magnitude;
                let negative = false;
                if (reducedCost > precision) {
                    magnitude = reducedCost;
                }
                else if (reducedCost < negPrecision &&
                    unrestrictedVars[varIndexByCol[c]] === true) {
                    magnitude = -reducedCost;
                    negative = true;
                }
                else {
                    continue;
                }
                if (hasBounds && rangeOf(this, varIndexByCol[c]) <= precision)
                    continue;
                const score = (magnitude * magnitude) / devexWeights[c];
                if (score > bestScore) {
                    bestScore = score;
                    enteringColumn = c;
                    enteringValue = magnitude;
                    isReducedCostNegative = negative;
                }
            }
        }
        else if (usePartialPricing) {
            // Partial pricing: scan columns in batches
            const startBatch = this.pricingBatchStart;
            let batchesScanned = 0;
            const totalBatches = Math.ceil(nColumns / batchSize);
            // Scan batches until we find an improving column or exhaust all batches
            while (enteringColumn === 0 && batchesScanned < totalBatches) {
                const batchStart = this.pricingBatchStart;
                const batchEnd = Math.min(batchStart + batchSize - 1, lastColumn);
                for (let c = batchStart; c <= batchEnd; c++) {
                    reducedCost = matrix[c]; // costRowOffset is 0
                    if (hasBounds && rangeOf(this, varIndexByCol[c]) <= precision)
                        continue;
                    if (hasBounds && rangeOf(this, varIndexByCol[c]) <= precision)
                        continue;
                    unrestricted = unrestrictedVars[varIndexByCol[c]] === true;
                    if (nOptionalObjectives > 0 &&
                        negPrecision < reducedCost &&
                        reducedCost < precision) {
                        optionalCostsColumns === null || optionalCostsColumns === void 0 ? void 0 : optionalCostsColumns.push(c);
                        continue;
                    }
                    if (unrestricted && reducedCost < 0) {
                        if (-reducedCost > enteringValue) {
                            enteringValue = -reducedCost;
                            enteringColumn = c;
                            isReducedCostNegative = true;
                        }
                        continue;
                    }
                    if (reducedCost > enteringValue) {
                        enteringValue = reducedCost;
                        enteringColumn = c;
                        isReducedCostNegative = false;
                    }
                }
                // Move to next batch (wrap around)
                this.pricingBatchStart = batchEnd >= lastColumn ? 1 : batchEnd + 1;
                batchesScanned++;
            }
            // Reset batch start if we found an improving column
            if (enteringColumn !== 0) {
                this.pricingBatchStart = startBatch;
            }
        }
        else {
            // Full pricing for small problems
            for (let c = 1; c <= lastColumn; c++) {
                reducedCost = matrix[c]; // costRowOffset is 0
                unrestricted = unrestrictedVars[varIndexByCol[c]] === true;
                if (nOptionalObjectives > 0 &&
                    negPrecision < reducedCost &&
                    reducedCost < precision) {
                    optionalCostsColumns === null || optionalCostsColumns === void 0 ? void 0 : optionalCostsColumns.push(c);
                    continue;
                }
                if (unrestricted && reducedCost < 0) {
                    if (-reducedCost > enteringValue) {
                        enteringValue = -reducedCost;
                        enteringColumn = c;
                        isReducedCostNegative = true;
                    }
                    continue;
                }
                if (reducedCost > enteringValue) {
                    enteringValue = reducedCost;
                    enteringColumn = c;
                    isReducedCostNegative = false;
                }
            }
        }
        if (nOptionalObjectives > 0) {
            let o = 0;
            while (enteringColumn === 0 &&
                optionalCostsColumns &&
                optionalCostsColumns.length > 0 &&
                o < nOptionalObjectives) {
                const optionalCostsColumns2 = [];
                const reducedCosts = this.optionalObjectives[o].reducedCosts;
                enteringValue = precision;
                for (let i = 0; i < optionalCostsColumns.length; i++) {
                    const c = optionalCostsColumns[i];
                    reducedCost = reducedCosts[c];
                    unrestricted = unrestrictedVars[varIndexByCol[c]] === true;
                    if (negPrecision < reducedCost && reducedCost < precision) {
                        optionalCostsColumns2.push(c);
                        continue;
                    }
                    if (unrestricted && reducedCost < 0) {
                        if (-reducedCost > enteringValue) {
                            enteringValue = -reducedCost;
                            enteringColumn = c;
                            isReducedCostNegative = true;
                        }
                        continue;
                    }
                    if (reducedCost > enteringValue) {
                        enteringValue = reducedCost;
                        enteringColumn = c;
                        isReducedCostNegative = false;
                    }
                }
                optionalCostsColumns = optionalCostsColumns2;
                o += 1;
            }
        }
        if (enteringColumn === 0) {
            this.setEvaluation();
            this.simplexIters += 1;
            return iterations;
        }
        // Harris two-pass ratio test (Harris 1973; Koberstein 2005 §6.2).
        // Basic value x_B(r) = rhs(r) - a(r) * t, where a is the entering
        // column oriented along the direction of motion. Only restricted rows
        // with a > 0 block; unrestricted basic variables may go negative.
        //   Pass 1: largest step if every blocking row may dip to -FEAS_TOL.
        //   Pass 2: among rows reaching zero within that step, take the
        //           largest |a| for a stable pivot.
        // Every blocking row counts, however small its ratio: skipping tiny
        // ratios overshoots and drives rows negative.
        // With column bounds, a row whose basic variable rises toward its
        // range also blocks (distance range - rhs, entry -a); it then leaves
        // at its upper bound by complementing it before the pivot.
        let leavingRow = 0;
        let leavingToUpper = false;
        let minQuotient = Infinity;
        let maxStep = Infinity;
        for (let r = 1; r <= lastRow; r++) {
            const rowVar = varIndexByRow[r];
            if (unrestrictedVars[rowVar] === true)
                continue;
            const rowOffset = r * width;
            const colValue = matrix[rowOffset + enteringColumn];
            const a = isReducedCostNegative ? -colValue : colValue;
            let step;
            // Distances are clamped at zero: a row already slightly past its
            // bound (beyond FEAS_TOL) would otherwise make the step negative,
            // leave no row eligible in pass 2, and fake an unbounded ray.
            if (a > HARRIS_PIVOT_TOL) {
                step = (Math.max(matrix[rowOffset + rhsColumn], 0) + HARRIS_FEAS_TOL) / a;
            }
            else if (hasBounds && a < -HARRIS_PIVOT_TOL) {
                const range = rangeOf(this, rowVar);
                if (range === Infinity)
                    continue;
                step = (Math.max(range - matrix[rowOffset + rhsColumn], 0) + HARRIS_FEAS_TOL) / -a;
            }
            else {
                continue;
            }
            if (step < maxStep)
                maxStep = step;
        }
        if (maxStep !== Infinity) {
            // Pass 2. In Bland mode anti-cycling needs Bland's rule on the
            // leaving side too (exact minimum ratio, smallest basic index);
            // Harris's largest-pivot choice can cycle on degenerate vertices.
            let bestPivot = 0;
            for (let r = 1; r <= lastRow; r++) {
                const rowVar = varIndexByRow[r];
                if (unrestrictedVars[rowVar] === true)
                    continue;
                const rowOffset = r * width;
                const colValue = matrix[rowOffset + enteringColumn];
                const a = isReducedCostNegative ? -colValue : colValue;
                let distance;
                let pivotSize;
                let toUpper = false;
                if (a > HARRIS_PIVOT_TOL) {
                    distance = matrix[rowOffset + rhsColumn];
                    pivotSize = a;
                }
                else if (hasBounds && a < -HARRIS_PIVOT_TOL) {
                    const range = rangeOf(this, rowVar);
                    if (range === Infinity)
                        continue;
                    distance = range - matrix[rowOffset + rhsColumn];
                    pivotSize = -a;
                    toUpper = true;
                }
                else {
                    continue;
                }
                const ratio = (distance > 0 ? distance : 0) / pivotSize;
                if (useBland) {
                    if (ratio < minQuotient ||
                        (ratio === minQuotient && rowVar < varIndexByRow[leavingRow])) {
                        minQuotient = ratio;
                        leavingRow = r;
                        leavingToUpper = toUpper;
                    }
                }
                else if (ratio <= maxStep && pivotSize > bestPivot) {
                    bestPivot = pivotSize;
                    leavingRow = r;
                    minQuotient = ratio;
                    leavingToUpper = toUpper;
                }
            }
        }
        // Bounded entering variable: if it reaches its own upper bound first,
        // complement it in place (a bound flip) instead of pivoting.
        if (hasBounds && !isReducedCostNegative) {
            const enteringRange = rangeOf(this, varIndexByCol[enteringColumn]);
            if (enteringRange < minQuotient) {
                flipColumnToUpper(this, enteringColumn);
                iterations += 1;
                continue;
            }
        }
        if (leavingRow !== 0) {
            if (leavingToUpper) {
                flipRowToUpper(this, leavingRow);
            }
            // The chosen row may sit slightly outside its bound (within
            // FEAS_TOL); snap it to zero so the step is never negative.
            const leavingRhs = leavingRow * width + rhsColumn;
            if (matrix[leavingRhs] < 0)
                matrix[leavingRhs] = 0;
        }
        if (minQuotient === Infinity) {
            this.evaluation = -Infinity;
            this.bounded = false;
            this.unboundedVarIndex = varIndexByCol[enteringColumn];
            return iterations;
        }
        if (cycleDetector) {
            const cycleData = cycleDetector.add(varIndexByRow[leavingRow], varIndexByCol[enteringColumn]);
            if (cycleData.length > 0) {
                this.model.messages.push("Cycle in phase 2");
                this.model.messages.push("Start :" + cycleData[0]);
                this.model.messages.push("Length :" + cycleData[1]);
                this.feasible = false;
                return iterations;
            }
        }
        if (devexWeights !== null) {
            // Devex update from the pivot row: w_j = max(w_j, (a_rj/a_rq)^2 w_q);
            // the leaving variable takes column q with max(w_q / a_rq^2, 1).
            const pivotRowOffset = leavingRow * width;
            const pivotElement = matrix[pivotRowOffset + enteringColumn];
            const enteringWeight = devexWeights[enteringColumn];
            let largest = 0;
            for (let c = 1; c <= lastColumn; c++) {
                const a = matrix[pivotRowOffset + c];
                if (a === 0 || c === enteringColumn)
                    continue;
                const ratio = a / pivotElement;
                const candidate = ratio * ratio * enteringWeight;
                if (candidate > devexWeights[c])
                    devexWeights[c] = candidate;
                if (devexWeights[c] > largest)
                    largest = devexWeights[c];
            }
            devexWeights[enteringColumn] = Math.max(enteringWeight / (pivotElement * pivotElement), 1);
            // Weights only grow; restart the reference framework when they
            // drift far from 1 so the approximation stays meaningful.
            if (largest > DEVEX_RESET)
                devexWeights.fill(1);
        }
        this.pivot(leavingRow, enteringColumn);
        iterations += 1;
    }
}
/** Devex: reset the reference weights once any exceeds this. */
const DEVEX_RESET = 1e6;
/** Dual ratio test: smallest leaving-row entry ever accepted as a pivot. */
const DUAL_PIVOT_TOL = 1e-9;
/** Dual ratio test: pivots smaller than this are avoided when a larger one exists. */
const DUAL_MIN_PIVOT = 1e-7;
/** Dual ratio test: likewise for pivots below this fraction of the row's largest entry. */
const DUAL_RELATIVE_MIN_PIVOT = 1e-6;
/** Dual Harris test: how far a reduced cost may overshoot zero in pass 1. */
const DUAL_FEAS_TOL = 1e-7;
/** Harris ratio test: smallest entering-column entry accepted as a pivot. */
const HARRIS_PIVOT_TOL = 1e-9;
/** Harris ratio test: how far a basic variable may dip below zero in pass 1. */
const HARRIS_FEAS_TOL = 1e-7;
/** Phase 1: basic variables this close to their bounds count as feasible. */
const PRIMAL_FEAS_TOL = HARRIS_FEAS_TOL;
// Pre-allocated typed arrays for pivot optimization (better cache locality)
let nonZeroColumns = new Int32Array(1024);
let pivotRowCache = new Float64Array(1024);
let pivotRowDense = new Float64Array(1024);
// Dual ratio test candidates of the current leaving row (phase 1).
let ratioColumns = new Int32Array(1024);
let ratioPivots = new Float64Array(1024);
let ratioSlacks = new Float64Array(1024);
/**
 * Pivot rows more than 80% non-zero take the dense update. Measured on MIPLIB:
 * dense wins on mas76/stein45 (-15 to -20%), the indexed update on blend2,
 * p0548 and fixnet6, and this threshold keeps both.
 */
const DENSE_ROW_RATIO = 1.25;
/**
 * With the WebAssembly kernel the dense update pays off for pivot rows more
 * than 1/8 non-zero (measured flat from 1/2 down to always; the floor is
 * there for huge, very sparse rows).
 */
const KERNEL_ROW_RATIO = 8;
/**
 * Perform a single simplex pivot operation.
 *
 * Swaps the entering variable (non-basic, in column) with the leaving variable
 * (basic, in row). Updates the entire matrix using cached pivot row values
 * for better cache locality. Also updates optional objective reduced costs.
 *
 * @param pivotRowIndex - Row of the leaving variable.
 * @param pivotColumnIndex - Column of the entering variable.
 */
function pivot(pivotRowIndex, pivotColumnIndex) {
    this.pivotCount++;
    const matrix = this.matrix;
    const width = this.width;
    // Ensure work arrays are large enough
    if (width > nonZeroColumns.length) {
        nonZeroColumns = new Int32Array(width * 2);
        pivotRowCache = new Float64Array(width * 2);
        pivotRowDense = new Float64Array(width * 2);
    }
    const pivotRowOffset = pivotRowIndex * width;
    const quotient = matrix[pivotRowOffset + pivotColumnIndex];
    const invQuotient = 1 / quotient;
    const height = this.height;
    const leavingBasicIndex = this.varIndexByRow[pivotRowIndex];
    const enteringBasicIndex = this.varIndexByCol[pivotColumnIndex];
    this.varIndexByRow[pivotRowIndex] = enteringBasicIndex;
    this.varIndexByCol[pivotColumnIndex] = leavingBasicIndex;
    this.rowByVarIndex[enteringBasicIndex] = pivotRowIndex;
    this.rowByVarIndex[leavingBasicIndex] = -1;
    this.colByVarIndex[enteringBasicIndex] = -1;
    this.colByVarIndex[leavingBasicIndex] = pivotColumnIndex;
    // A matrix in WebAssembly memory gets the SIMD kernel: it normalizes the
    // pivot row and then updates every other row in one call, which wins
    // down to much sparser pivot rows than the JS update.
    const kernel = kernelOf(matrix);
    let nNonZeroColumns = 0;
    if (kernel !== undefined && width <= kernel.pivotRow.length) {
        const kept = kernel.normalize(pivotRowOffset * 8, width, quotient, kernel.pivotRowOffset);
        matrix[pivotRowOffset + pivotColumnIndex] = invQuotient;
        const useKernel = kept * KERNEL_ROW_RATIO > width;
        const hasOptionalObjectives = this.optionalObjectives.length > 0;
        if (!useKernel || hasOptionalObjectives) {
            // The JS update and the optional objectives need the index list.
            const kernelRow = kernel.pivotRow;
            for (let c = 0; c < width; c++) {
                const value = kernelRow[c];
                if (value !== 0) {
                    nonZeroColumns[nNonZeroColumns] = c;
                    pivotRowCache[nNonZeroColumns] = value;
                    nNonZeroColumns++;
                }
            }
        }
        if (useKernel) {
            kernel.update(kernel.pivotRowOffset, width, height, pivotRowIndex, pivotColumnIndex, quotient);
            if (hasOptionalObjectives) {
                updateOptionalObjectives(this, pivotColumnIndex, nNonZeroColumns, invQuotient);
            }
            return;
        }
    }
    else {
        // Normalize pivot row, track non-zero columns, and cache values for locality
        for (let c = 0; c < width; c++) {
            const idx = pivotRowOffset + c;
            const val = matrix[idx];
            const normalized = val / quotient;
            // Entries that are (or normalize to) noise are zeroed here, once,
            // so the row updates below can run without a branch per entry.
            if (!(normalized >= -1e-16 && normalized <= 1e-16) &&
                !(val >= -1e-16 && val <= 1e-16)) {
                matrix[idx] = normalized;
                nonZeroColumns[nNonZeroColumns] = c;
                pivotRowCache[nNonZeroColumns] = normalized;
                nNonZeroColumns++;
            }
            else {
                matrix[idx] = 0;
            }
        }
        matrix[pivotRowOffset + pivotColumnIndex] = invQuotient;
    }
    const dense = nNonZeroColumns * DENSE_ROW_RATIO > width;
    if (dense) {
        pivotRowDense.fill(0, 0, width);
        for (let i = 0; i < nNonZeroColumns; i++) {
            pivotRowDense[nonZeroColumns[i]] = pivotRowCache[i];
        }
    }
    const width4 = width - 3;
    const nNonZero2 = nNonZeroColumns - 1;
    // Update all other rows using cached pivot row values
    for (let r = 0; r < height; r++) {
        if (r !== pivotRowIndex) {
            const rowOffset = r * width;
            const pivotColVal = matrix[rowOffset + pivotColumnIndex];
            if (!(pivotColVal >= -1e-16 && pivotColVal <= 1e-16)) {
                const coefficient = pivotColVal;
                if (!(coefficient >= -1e-16 && coefficient <= 1e-16)) {
                    if (dense) {
                        // Mostly non-zero pivot row: a straight pass over the
                        // row beats the indexed gather (x - c * 0 leaves x as
                        // it was, so the result is the same).
                        let c = 0;
                        for (; c < width4; c += 4) {
                            const o = rowOffset + c;
                            matrix[o] -= coefficient * pivotRowDense[c];
                            matrix[o + 1] -= coefficient * pivotRowDense[c + 1];
                            matrix[o + 2] -= coefficient * pivotRowDense[c + 2];
                            matrix[o + 3] -= coefficient * pivotRowDense[c + 3];
                        }
                        for (; c < width; c++) {
                            matrix[rowOffset + c] -= coefficient * pivotRowDense[c];
                        }
                    }
                    else {
                        // Use cached pivot row values for better cache locality
                        let i = 0;
                        for (; i < nNonZero2; i += 2) {
                            matrix[rowOffset + nonZeroColumns[i]] -= coefficient * pivotRowCache[i];
                            matrix[rowOffset + nonZeroColumns[i + 1]] -=
                                coefficient * pivotRowCache[i + 1];
                        }
                        if (i < nNonZeroColumns) {
                            matrix[rowOffset + nonZeroColumns[i]] -= coefficient * pivotRowCache[i];
                        }
                    }
                    matrix[rowOffset + pivotColumnIndex] = -coefficient / quotient;
                }
                else if (coefficient !== 0) {
                    matrix[rowOffset + pivotColumnIndex] = 0;
                }
            }
        }
    }
    updateOptionalObjectives(this, pivotColumnIndex, nNonZeroColumns, invQuotient);
}
/** Apply the pivot to the optional objectives' reduced costs (cached pivot row). */
function updateOptionalObjectives(tableau, pivotColumnIndex, nNonZeroColumns, invQuotient) {
    const optionalObjectives = tableau.optionalObjectives;
    const nOptionalObjectives = optionalObjectives.length;
    for (let o = 0; o < nOptionalObjectives; o++) {
        const reducedCosts = optionalObjectives[o].reducedCosts;
        const coefficient = reducedCosts[pivotColumnIndex];
        if (coefficient !== 0) {
            for (let i = 0; i < nNonZeroColumns; i++) {
                const c = nonZeroColumns[i];
                reducedCosts[c] -= coefficient * pivotRowCache[i];
            }
            reducedCosts[pivotColumnIndex] = -coefficient * invQuotient;
        }
    }
}
/**
 * Legacy O(n^2) cycle detection by brute-force pair comparison.
 * Superseded by CycleDetector but retained for API compatibility.
 *
 * @param varIndexes - Array of [leaving, entering] pairs from pivot history.
 * @returns [startIndex, cycleLength] if cycle found, empty array otherwise.
 */
function checkForCycles(varIndexes) {
    for (let e1 = 0; e1 < varIndexes.length - 1; e1++) {
        for (let e2 = e1 + 1; e2 < varIndexes.length; e2++) {
            const elt1 = varIndexes[e1];
            const elt2 = varIndexes[e2];
            if (elt1[0] === elt2[0] && elt1[1] === elt2[1]) {
                if (e2 - e1 > varIndexes.length - e2) {
                    break;
                }
                let cycleFound = true;
                for (let i = 1; i < e2 - e1; i++) {
                    const tmp1 = varIndexes[e1 + i];
                    const tmp2 = varIndexes[e2 + i];
                    if (tmp1[0] !== tmp2[0] || tmp1[1] !== tmp2[1]) {
                        cycleFound = false;
                        break;
                    }
                }
                if (cycleFound) {
                    return [e1, e2 - e1];
                }
            }
        }
    }
    return [];
}

/**
 * Add bound constraints (cuts) to the tableau for branch-and-bound.
 *
 * Each cut adds a new row enforcing a variable bound (x >= value or x <= value).
 * The matrix is grown with 50% over-allocation to reduce reallocation frequency.
 * New slack variables are created for each added row.
 *
 * @param cutConstraints - Array of bound constraints to add.
 */
function addCutConstraints(cutConstraints) {
    const nCutConstraints = cutConstraints.length;
    const height = this.height;
    const heightWithCuts = height + nCutConstraints;
    const width = this.width;
    const lastColumn = width - 1;
    // Grow the matrix to accommodate new rows (with over-allocation to reduce reallocation frequency)
    const oldMatrix = this.matrix;
    const newSize = heightWithCuts * width;
    if (oldMatrix.length < newSize) {
        // Over-allocate by 50% to reduce future reallocations
        const allocSize = Math.ceil(newSize * 1.5);
        const newMatrix = allocMatrix(allocSize, this.width);
        newMatrix.set(oldMatrix);
        this.matrix = newMatrix;
    }
    const matrix = this.matrix;
    this.height = heightWithCuts;
    this.nVars = this.width + this.height - 2;
    // Cache array references for faster access in loop
    const rhsColumn = this.rhsColumn;
    const rowByVarIndex = this.rowByVarIndex;
    const colByVarIndex = this.colByVarIndex;
    const varIndexByRow = this.varIndexByRow;
    const variablesPerIndex = this.variablesPerIndex;
    for (let h = 0; h < nCutConstraints; h += 1) {
        const cut = cutConstraints[h];
        const cutRow = height + h;
        const cutRowOffset = cutRow * width;
        const sign = cut.type === "min" ? -1 : 1;
        const varIndex = cut.varIndex;
        let varRowIndex = rowByVarIndex[varIndex];
        if (varRowIndex === -1) {
            matrix[cutRowOffset + rhsColumn] = sign * cut.value;
            for (let c = 1; c <= lastColumn; c += 1) {
                matrix[cutRowOffset + c] = 0;
            }
            matrix[cutRowOffset + colByVarIndex[varIndex]] = sign;
        }
        else {
            const varRowOffset = varRowIndex * width;
            const varValue = matrix[varRowOffset + rhsColumn];
            matrix[cutRowOffset + rhsColumn] = sign * (cut.value - varValue);
            for (let c = 1; c <= lastColumn; c += 1) {
                matrix[cutRowOffset + c] = -sign * matrix[varRowOffset + c];
            }
        }
        varRowIndex = this.getNewElementIndex();
        varIndexByRow[cutRow] = varRowIndex;
        rowByVarIndex[varRowIndex] = cutRow;
        colByVarIndex[varRowIndex] = -1;
        variablesPerIndex[varRowIndex] = new SlackVariable("s" + varRowIndex, varRowIndex);
        this.nVars += 1;
    }
}
/**
 * Add a lower-bound Mixed Integer Rounding (MIR) cut from the given row.
 *
 * Generates a Gomory-style cut that is valid for integer solutions but
 * removes the current fractional LP relaxation point. The cut coefficients
 * are derived from the fractional parts of the tableau row.
 *
 * @param rowIndex - Row of the fractional integer variable to cut on.
 * @returns True if a cut was successfully added, false if the row is unsuitable.
 */
function addLowerBoundMIRCut(rowIndex) {
    if (rowIndex === this.costRowIndex) {
        return false;
    }
    const width = this.width;
    const matrix = this.matrix;
    const cutRowOffset = rowIndex * width;
    const integerVar = this.variablesPerIndex[this.varIndexByRow[rowIndex]];
    if (integerVar === undefined || !integerVar.isInteger) {
        return false;
    }
    const rhsValue = matrix[cutRowOffset + this.rhsColumn];
    const fractionalPart = rhsValue - Math.floor(rhsValue);
    if (fractionalPart < this.precision || fractionalPart > 1 - this.precision) {
        return false;
    }
    const height = this.height;
    const newRowOffset = height * width;
    // Grow matrix to add new row (with over-allocation to reduce reallocation frequency)
    const newSize = (height + 1) * width;
    if (matrix.length < newSize) {
        // Over-allocate by 50% to reduce future reallocations
        const allocSize = Math.ceil(newSize * 1.5);
        const newMatrix = allocMatrix(allocSize, this.width);
        newMatrix.set(matrix);
        this.matrix = newMatrix;
    }
    const mat = this.matrix;
    this.height += 1;
    this.nVars += 1;
    const slackVarIndex = this.getNewElementIndex();
    this.varIndexByRow[height] = slackVarIndex;
    this.rowByVarIndex[slackVarIndex] = height;
    this.colByVarIndex[slackVarIndex] = -1;
    this.variablesPerIndex[slackVarIndex] = new SlackVariable("s" + slackVarIndex, slackVarIndex);
    const rhsColumn = this.rhsColumn;
    mat[newRowOffset + rhsColumn] = Math.floor(rhsValue);
    // Cache array references for faster access in hot loop
    const variablesPerIndex = this.variablesPerIndex;
    const varIndexByCol = this.varIndexByCol;
    const varIndexByColLen = varIndexByCol.length;
    const oneMinusFrac = 1 - fractionalPart;
    for (let colIndex = 1; colIndex < varIndexByColLen; colIndex += 1) {
        const variable = variablesPerIndex[varIndexByCol[colIndex]];
        const coefficient = mat[cutRowOffset + colIndex];
        if (variable !== undefined && variable.isInteger) {
            const floorCoeff = Math.floor(coefficient);
            const termCoeff = floorCoeff + Math.max(0, coefficient - floorCoeff - fractionalPart) / oneMinusFrac;
            mat[newRowOffset + colIndex] = termCoeff;
        }
        else {
            mat[newRowOffset + colIndex] = Math.min(0, coefficient / oneMinusFrac);
        }
    }
    for (let c = 0; c < width; c += 1) {
        mat[newRowOffset + c] -= mat[cutRowOffset + c];
    }
    return true;
}
/**
 * Add an upper-bound Mixed Integer Rounding (MIR) cut from the given row.
 *
 * Similar to addLowerBoundMIRCut but derives coefficients for the complementary
 * direction. Effective when the fractional variable is closer to its ceiling.
 *
 * @param rowIndex - Row of the fractional integer variable to cut on.
 * @returns True if a cut was successfully added, false if the row is unsuitable.
 */
function addUpperBoundMIRCut(rowIndex) {
    if (rowIndex === this.costRowIndex) {
        return false;
    }
    const width = this.width;
    const matrix = this.matrix;
    const cutRowOffset = rowIndex * width;
    const integerVar = this.variablesPerIndex[this.varIndexByRow[rowIndex]];
    if (integerVar === undefined || !integerVar.isInteger) {
        return false;
    }
    const rhsValue = matrix[cutRowOffset + this.rhsColumn];
    const fractionalPart = rhsValue - Math.floor(rhsValue);
    if (fractionalPart < this.precision || fractionalPart > 1 - this.precision) {
        return false;
    }
    const height = this.height;
    const newRowOffset = height * width;
    // Grow matrix to add new row (with over-allocation to reduce reallocation frequency)
    const newSize = (height + 1) * width;
    if (matrix.length < newSize) {
        // Over-allocate by 50% to reduce future reallocations
        const allocSize = Math.ceil(newSize * 1.5);
        const newMatrix = allocMatrix(allocSize, this.width);
        newMatrix.set(matrix);
        this.matrix = newMatrix;
    }
    const mat = this.matrix;
    this.height += 1;
    this.nVars += 1;
    const slackVarIndex = this.getNewElementIndex();
    this.varIndexByRow[height] = slackVarIndex;
    this.rowByVarIndex[slackVarIndex] = height;
    this.colByVarIndex[slackVarIndex] = -1;
    this.variablesPerIndex[slackVarIndex] = new SlackVariable("s" + slackVarIndex, slackVarIndex);
    const rhsColumn = this.rhsColumn;
    mat[newRowOffset + rhsColumn] = -fractionalPart;
    // Cache array references for faster access in hot loop
    const variablesPerIndex = this.variablesPerIndex;
    const varIndexByCol = this.varIndexByCol;
    const varIndexByColLen = varIndexByCol.length;
    const oneMinusFrac = 1 - fractionalPart;
    for (let colIndex = 1; colIndex < varIndexByColLen; colIndex += 1) {
        const variable = variablesPerIndex[varIndexByCol[colIndex]];
        const coefficient = mat[cutRowOffset + colIndex];
        const termCoeff = coefficient - Math.floor(coefficient);
        if (variable !== undefined && variable.isInteger) {
            mat[newRowOffset + colIndex] =
                termCoeff <= fractionalPart
                    ? -termCoeff
                    : (-(1 - termCoeff) * fractionalPart) / termCoeff;
        }
        else {
            mat[newRowOffset + colIndex] =
                coefficient >= 0 ? -coefficient : (coefficient * fractionalPart) / oneMinusFrac;
        }
    }
    return true;
}
/**
 * Apply MIR cuts to all rows with fractional integer basic variables.
 *
 * Iterates through constraint rows, adding lower-bound MIR cuts where
 * applicable. Limited to 10 cuts per call to avoid excessive tableau growth.
 */
function applyMIRCuts() {
    const height = this.height;
    let cutsAdded = 0;
    const maxCuts = 10; // Limit cuts per iteration to avoid excessive growth
    for (let r = 1; r < height && cutsAdded < maxCuts; r++) {
        // Try lower bound MIR cut first (typically more effective)
        if (this.addLowerBoundMIRCut(r)) {
            cutsAdded++;
        }
    }
}

/**
 * @file src/tableau/dynamic-modification.ts
 * @description Runtime tableau modification operations
 *
 * Supports modifying the LP after initial solve:
 * - Add/remove constraints
 * - Add/remove variables
 * - Update constraint coefficients and RHS values
 * - Update objective function costs
 *
 * Functions are designed to be bound to a Tableau instance via `this`.
 */
/** Equilibration factor a constraint row is stored with (Tableau.rowScale; 1 if none). */
function rowScaleOf(tableau, constraintIndex) {
    const rowScale = tableau.rowScale;
    return rowScale !== undefined &&
        constraintIndex < rowScale.length &&
        rowScale[constraintIndex] > 0
        ? rowScale[constraintIndex]
        : 1;
}
/**
 * Ensure a variable is in the basis (basic). If non-basic, pivot it in.
 *
 * @param varIndex - Internal index of the variable to make basic.
 * @returns Row index where the variable is now basic.
 */
function putInBase(varIndex) {
    const width = this.width;
    let r = this.rowByVarIndex[varIndex];
    if (r === -1) {
        const c = this.colByVarIndex[varIndex];
        for (let r1 = 1; r1 < this.height; r1 += 1) {
            const coefficient = this.matrix[r1 * width + c];
            if (coefficient < -this.precision || this.precision < coefficient) {
                r = r1;
                break;
            }
        }
        this.pivot(r, c);
    }
    return r;
}
/**
 * Ensure a variable is non-basic. If currently basic, pivot it out.
 *
 * @param varIndex - Internal index of the variable to make non-basic.
 * @returns Column index where the variable is now non-basic.
 */
function takeOutOfBase(varIndex) {
    const width = this.width;
    let c = this.colByVarIndex[varIndex];
    if (c === -1) {
        const r = this.rowByVarIndex[varIndex];
        const pivotRowOffset = r * width;
        for (let c1 = 1; c1 < this.width; c1 += 1) {
            const coefficient = this.matrix[pivotRowOffset + c1];
            if (coefficient < -this.precision || this.precision < coefficient) {
                c = c1;
                break;
            }
        }
        this.pivot(r, c);
    }
    return c;
}
/**
 * Read current variable values from the tableau matrix into Variable.value.
 * Non-basic variables get value 0; basic variables get their RHS value (rounded).
 */
function updateVariableValues() {
    const width = this.width;
    const matrix = this.matrix;
    const rhsColumn = this.rhsColumn;
    const nVars = this.variables.length;
    const roundingCoeff = Math.round(1 / this.precision);
    for (let v = 0; v < nVars; v += 1) {
        const variable = this.variables[v];
        const varIndex = variable.index;
        const r = this.rowByVarIndex[varIndex];
        if (r === -1) {
            variable.value = this.hasBounds ? actualValue(this, varIndex) : 0;
        }
        else {
            const varValue = toActual(this, varIndex, matrix[r * width + rhsColumn]);
            variable.value =
                Math.round((varValue + Number.EPSILON) * roundingCoeff) / roundingCoeff;
        }
    }
}
/**
 * Update a constraint's RHS value in the current tableau.
 *
 * If the constraint's slack is basic, directly adjusts the RHS cell.
 * If non-basic, propagates the change through all rows using the slack column.
 *
 * @param constraint - The constraint to update.
 * @param difference - Amount to subtract from the current RHS.
 */
function updateRightHandSide(constraint, difference) {
    const width = this.width;
    const matrix = this.matrix;
    const rhsColumn = this.rhsColumn;
    const lastRow = this.height - 1;
    const constraintRow = this.rowByVarIndex[constraint.index];
    // The row is stored equilibrated (see Tableau.rowScale).
    difference *= rowScaleOf(this, constraint.index);
    if (constraintRow === -1) {
        const slackColumn = this.colByVarIndex[constraint.index];
        for (let r = 0; r <= lastRow; r += 1) {
            const rowOffset = r * width;
            matrix[rowOffset + rhsColumn] -= difference * matrix[rowOffset + slackColumn];
        }
        const nOptionalObjectives = this.optionalObjectives.length;
        if (nOptionalObjectives > 0) {
            for (let o = 0; o < nOptionalObjectives; o += 1) {
                const reducedCosts = this.optionalObjectives[o].reducedCosts;
                reducedCosts[rhsColumn] -= difference * reducedCosts[slackColumn];
            }
        }
    }
    else {
        matrix[constraintRow * width + rhsColumn] -= difference;
    }
}
/**
 * Update a variable's coefficient in a constraint within the active tableau.
 *
 * Ensures the constraint is basic (via putInBase) then applies the coefficient
 * change. Handles both basic and non-basic target variables.
 *
 * @param constraint - The constraint being modified.
 * @param variable - The variable whose coefficient is changing.
 * @param difference - Amount to add to the current coefficient.
 * @throws If constraint.index equals variable.index.
 */
function updateConstraintCoefficient(constraint, variable, difference) {
    if (constraint.index === variable.index) {
        throw new Error("[Tableau.updateConstraintCoefficient] constraint index should not be equal to variable index !");
    }
    const width = this.width;
    const matrix = this.matrix;
    const r = this.putInBase(constraint.index);
    // The row is stored equilibrated (see Tableau.rowScale).
    difference *= rowScaleOf(this, constraint.index);
    const rowOffset = r * width;
    const colVar = this.colByVarIndex[variable.index];
    if (colVar === -1) {
        const rowVar = this.rowByVarIndex[variable.index];
        const rowVarOffset = rowVar * width;
        for (let c = 0; c < width; c += 1) {
            matrix[rowOffset + c] += difference * matrix[rowVarOffset + c];
        }
    }
    else {
        matrix[rowOffset + colVar] -= difference;
    }
}
/**
 * Update a variable's objective coefficient in the active tableau.
 *
 * If the variable is basic, propagates the cost change through the cost row
 * (or optional objective's reduced costs). If non-basic, directly updates its column.
 *
 * @param variable - The variable whose cost is changing.
 * @param difference - Amount to add to the current reduced cost.
 */
function updateCost(variable, difference) {
    const width = this.width;
    const matrix = this.matrix;
    const varIndex = variable.index;
    const lastColumn = width - 1;
    const varColumn = this.colByVarIndex[varIndex];
    if (varColumn === -1) {
        const variableRowOffset = this.rowByVarIndex[varIndex] * width;
        if (variable.priority === 0) {
            // Cost row is row 0
            for (let c = 0; c <= lastColumn; c += 1) {
                matrix[c] += difference * matrix[variableRowOffset + c];
            }
        }
        else {
            const reducedCosts = this.objectivesByPriority[variable.priority].reducedCosts;
            for (let c = 0; c <= lastColumn; c += 1) {
                reducedCosts[c] += difference * matrix[variableRowOffset + c];
            }
        }
    }
    else {
        matrix[varColumn] -= difference; // row 0, col varColumn
    }
}
/**
 * Add a new constraint row to the active tableau.
 *
 * Appends a new row with the constraint's terms expressed in the current basis.
 * Grows the matrix capacity with exponential growth strategy if needed.
 * The constraint's slack variable becomes the basic variable in the new row.
 *
 * @param constraint - The constraint to add (with terms already populated).
 */
function addConstraint(constraint) {
    const sign = constraint.isUpperBound ? 1 : -1;
    const lastRow = this.height;
    const width = this.width;
    const lastColumn = width - 1;
    // Check if we need to grow the matrix capacity (using exponential growth)
    const newRowCount = lastRow + 1;
    const requiredSize = newRowCount * width;
    if (this.matrix.length < requiredSize) {
        // Use exponential growth strategy (1.5x) with minimum increment
        const currentCapacity = this.matrix.length;
        const minGrowth = Math.max(width * 16, Math.floor(currentCapacity * 0.5));
        const newCapacity = currentCapacity + minGrowth;
        const oldMatrix = this.matrix;
        const newMatrix = allocMatrix(newCapacity, this.width);
        newMatrix.set(oldMatrix);
        this.matrix = newMatrix;
    }
    const matrix = this.matrix;
    const constraintRowOffset = lastRow * width;
    // Zero out the new row
    for (let c = 0; c <= lastColumn; c += 1) {
        matrix[constraintRowOffset + c] = 0;
    }
    matrix[constraintRowOffset + this.rhsColumn] = sign * constraint.rhs;
    const terms = constraint.terms;
    const nTerms = terms.length;
    for (let t = 0; t < nTerms; t += 1) {
        const term = terms[t];
        const coefficient = term.coefficient;
        const varIndex = term.variable.index;
        const varRowIndex = this.rowByVarIndex[varIndex];
        if (varRowIndex === -1) {
            matrix[constraintRowOffset + this.colByVarIndex[varIndex]] += sign * coefficient;
        }
        else {
            const varRowOffset = varRowIndex * width;
            for (let c = 0; c <= lastColumn; c += 1) {
                matrix[constraintRowOffset + c] -= sign * coefficient * matrix[varRowOffset + c];
            }
        }
    }
    const slackIndex = constraint.index;
    this.varIndexByRow[lastRow] = slackIndex;
    this.rowByVarIndex[slackIndex] = lastRow;
    this.colByVarIndex[slackIndex] = -1;
    this.height += 1;
}
/**
 * Remove a constraint from the active tableau.
 *
 * Pivots the constraint's slack into the basis, swaps the row with the last row,
 * and decrements the height. The slack variable's index is returned to the pool.
 *
 * @param constraint - The constraint to remove.
 */
function removeConstraint(constraint) {
    const slackIndex = constraint.index;
    const lastRow = this.height - 1;
    const width = this.width;
    const matrix = this.matrix;
    const r = this.putInBase(slackIndex);
    // Swap row r with lastRow
    const rowOffset = r * width;
    const lastRowOffset = lastRow * width;
    for (let c = 0; c < width; c++) {
        const tmp = matrix[lastRowOffset + c];
        matrix[lastRowOffset + c] = matrix[rowOffset + c];
        matrix[rowOffset + c] = tmp;
    }
    this.varIndexByRow[r] = this.varIndexByRow[lastRow];
    this.varIndexByRow[lastRow] = -1;
    this.rowByVarIndex[slackIndex] = -1;
    this.availableIndexes[this.availableIndexes.length] = slackIndex;
    constraint.slack.index = -1;
    this.height -= 1;
}
/**
 * Add a new variable (column) to the active tableau.
 *
 * Requires reallocating the matrix since the stride (width) changes.
 * Sets the variable's reduced cost in the appropriate objective row.
 *
 * @param variable - The variable to add (cost and priority must be set).
 */
function addVariable(variable) {
    this.height - 1;
    const oldWidth = this.width;
    const newWidth = oldWidth + 1;
    const height = this.height;
    const cost = this.model.isMinimization === true ? -variable.cost : variable.cost;
    const priority = variable.priority;
    // Need to expand the matrix to add a new column
    // This requires reallocating and copying with new layout
    // Note: Column capacity optimization would require changing all matrix access
    // to use capacity as stride, which is too invasive. Keep simple reallocation.
    const oldMatrix = this.matrix;
    const newMatrix = allocMatrix(height * newWidth, newWidth);
    // Copy old data with new width
    for (let r = 0; r < height; r++) {
        const oldOffset = r * oldWidth;
        const newOffset = r * newWidth;
        for (let c = 0; c < oldWidth; c++) {
            newMatrix[newOffset + c] = oldMatrix[oldOffset + c];
        }
        // New column is 0 by default
    }
    this.matrix = newMatrix;
    this.width = newWidth;
    const lastColumn = newWidth - 1;
    const nOptionalObjectives = this.optionalObjectives.length;
    if (nOptionalObjectives > 0) {
        for (let o = 0; o < nOptionalObjectives; o += 1) {
            this.optionalObjectives[o].reducedCosts[lastColumn] = 0;
        }
    }
    if (priority === 0) {
        newMatrix[lastColumn] = cost; // row 0, col lastColumn
    }
    else {
        this.setOptionalObjective(priority, lastColumn, cost);
        newMatrix[lastColumn] = 0;
    }
    this.colByVarIndex[variable.index] = lastColumn;
    this.varIndexByCol[lastColumn] = variable.index;
}
/**
 * Remove a variable (column) from the active tableau.
 *
 * Pivots the variable out of the basis if basic, then overwrites its column
 * with the last column and decrements width. The variable index is recycled.
 *
 * @param variable - The variable to remove.
 */
function removeVariable(variable) {
    const varIndex = variable.index;
    const width = this.width;
    const matrix = this.matrix;
    const lastColumn = width - 1;
    const c = this.takeOutOfBase(varIndex);
    const lastRow = this.height - 1;
    for (let r = 0; r <= lastRow; r += 1) {
        const rowOffset = r * width;
        matrix[rowOffset + c] = matrix[rowOffset + lastColumn];
    }
    this.varIndexByCol[c] = this.varIndexByCol[lastColumn];
    this.rowByVarIndex[varIndex] = -1;
    this.colByVarIndex[varIndex] = -1;
    this.availableIndexes[this.availableIndexes.length] = varIndex;
    this.width -= 1;
}

/**
 * Create a deep copy of this tableau's state.
 *
 * Copies all mutable state (matrix, index arrays, optional objectives) while
 * sharing immutable references (variables, model). The matrix is copied using
 * the Float64Array constructor for maximum speed.
 *
 * @returns A new Tableau instance with identical state.
 */
function copy() {
    const copy = new this.constructor(this.precision, this.branchAndCutService);
    copy.width = this.width;
    copy.height = this.height;
    copy.nVars = this.nVars;
    copy.model = this.model;
    copy.variables = this.variables;
    copy.variablesPerIndex = this.variablesPerIndex;
    copy.unrestrictedVars = this.unrestrictedVars;
    copy.lastElementIndex = this.lastElementIndex;
    copy.varIndexByRow = this.varIndexByRow.slice();
    copy.varIndexByCol = this.varIndexByCol.slice();
    copy.rowByVarIndex = this.rowByVarIndex.slice();
    copy.colByVarIndex = this.colByVarIndex.slice();
    copy.availableIndexes = this.availableIndexes.slice();
    const optionalObjectivesCopy = [];
    for (let o = 0; o < this.optionalObjectives.length; o++) {
        optionalObjectivesCopy[o] = this.optionalObjectives[o].copy();
    }
    copy.optionalObjectives = optionalObjectivesCopy;
    copy.objectivesByPriority = { ...this.objectivesByPriority };
    copy.optionalObjectivePerPriority = { ...this.optionalObjectivePerPriority };
    // Fast Float64Array copy using constructor
    copy.matrix = allocMatrix(this.matrix.length, this.width);
    copy.matrix.set(this.matrix);
    restoreBounds(copy, captureBounds(this));
    return copy;
}
/**
 * Snapshot the current tableau state for later restoration.
 * Used before branch-and-cut to establish a root state that branches can revert to.
 */
function save() {
    this.savedState = this.copy();
}
/**
 * Restore the tableau to the previously saved state.
 *
 * Copies all mutable arrays from the saved snapshot back into the current tableau.
 * Uses `Float64Array.set()` for efficient matrix restoration and explicit loops
 * for index arrays to avoid allocation.
 *
 * No-op if no state has been saved.
 */
function restore() {
    if (this.savedState === null) {
        return;
    }
    const save = this.savedState;
    this.nVars = save.nVars;
    this.model = save.model;
    this.variables = save.variables;
    this.variablesPerIndex = save.variablesPerIndex;
    this.unrestrictedVars = save.unrestrictedVars;
    this.lastElementIndex = save.lastElementIndex;
    this.width = save.width;
    this.height = save.height;
    // Fast Float64Array restore using set()
    this.matrix.set(save.matrix);
    const savedBasicIndexes = save.varIndexByRow;
    const height = this.height;
    for (let c = 0; c < height; c += 1) {
        this.varIndexByRow[c] = savedBasicIndexes[c];
    }
    this.varIndexByRow.length = height;
    const savedNonBasicIndexes = save.varIndexByCol;
    const width = this.width;
    for (let r = 0; r < width; r += 1) {
        this.varIndexByCol[r] = savedNonBasicIndexes[r];
    }
    this.varIndexByCol.length = width;
    const savedRows = save.rowByVarIndex;
    const savedCols = save.colByVarIndex;
    for (let v = 0; v < this.nVars; v += 1) {
        this.rowByVarIndex[v] = savedRows[v];
        this.colByVarIndex[v] = savedCols[v];
    }
    restoreBounds(this, captureBounds(save));
    if (save.optionalObjectives.length > 0 && this.optionalObjectives.length > 0) {
        this.optionalObjectives = [];
        this.optionalObjectivePerPriority = {};
        for (let o = 0; o < save.optionalObjectives.length; o++) {
            const optionalObjectiveCopy = save.optionalObjectives[o].copy();
            this.optionalObjectives[o] = optionalObjectiveCopy;
            this.optionalObjectivePerPriority[optionalObjectiveCopy.priority] =
                optionalObjectiveCopy;
            this.objectivesByPriority[optionalObjectiveCopy.priority] = optionalObjectiveCopy;
        }
    }
}
/**
 * Capture the current node's LP state so a queued child can later resume
 * from it instead of re-solving from the root.
 */
function snapshot(reuse = null) {
    var _a;
    const cells = this.height * this.width;
    let matrix;
    if (reuse !== null && reuse.matrix.length === cells) {
        matrix = reuse.matrix;
        matrix.set(this.matrix.subarray(0, cells));
    }
    else {
        matrix = this.matrix.slice(0, cells);
    }
    const copyInto = (source, length, target) => {
        if (target === undefined)
            return source.slice(0, length);
        for (let i = 0; i < length; i++)
            target[i] = source[i];
        target.length = length;
        return target;
    };
    return {
        matrix,
        height: this.height,
        nVars: this.nVars,
        lastElementIndex: this.lastElementIndex,
        varIndexByRow: copyInto(this.varIndexByRow, this.height, reuse === null || reuse === void 0 ? void 0 : reuse.varIndexByRow),
        varIndexByCol: copyInto(this.varIndexByCol, this.width, reuse === null || reuse === void 0 ? void 0 : reuse.varIndexByCol),
        rowByVarIndex: copyInto(this.rowByVarIndex, this.nVars, reuse === null || reuse === void 0 ? void 0 : reuse.rowByVarIndex),
        colByVarIndex: copyInto(this.colByVarIndex, this.nVars, reuse === null || reuse === void 0 ? void 0 : reuse.colByVarIndex),
        availableIndexes: this.availableIndexes.slice(),
        bounds: captureBounds(this, (_a = reuse === null || reuse === void 0 ? void 0 : reuse.bounds) !== null && _a !== void 0 ? _a : null),
    };
}
/**
 * Load a state captured by `snapshot`. The width must not have changed.
 */
function loadSnapshot(snap) {
    if (this.matrix.length < snap.matrix.length) {
        this.matrix = allocMatrix(Math.ceil(snap.matrix.length * 1.5), this.width);
    }
    this.matrix.set(snap.matrix);
    this.height = snap.height;
    this.nVars = snap.nVars;
    this.lastElementIndex = snap.lastElementIndex;
    const varIndexByRow = this.varIndexByRow;
    for (let r = 0; r < snap.height; r++)
        varIndexByRow[r] = snap.varIndexByRow[r];
    varIndexByRow.length = snap.height;
    const varIndexByCol = this.varIndexByCol;
    for (let c = 0; c < snap.varIndexByCol.length; c++)
        varIndexByCol[c] = snap.varIndexByCol[c];
    const rowByVarIndex = this.rowByVarIndex;
    const colByVarIndex = this.colByVarIndex;
    for (let v = 0; v < snap.nVars; v++) {
        rowByVarIndex[v] = snap.rowByVarIndex[v];
        colByVarIndex[v] = snap.colByVarIndex[v];
    }
    this.availableIndexes = snap.availableIndexes.slice();
    restoreBounds(this, snap.bounds);
}

/**
 * @file src/tableau/mip-utils.ts
 * @description Mixed-integer programming utility functions
 *
 * Provides helper functions for MIP solving:
 * - Checking integrality of current solution
 * - Variable selection for branching (most fractional, etc.)
 * - Fractional volume computation
 *
 * Functions are designed to be bound to a Tableau instance via `this`.
 */
/** Distance from a numeric value to its nearest integer. */
function integerDistance(value) {
    return Math.abs(value - Math.floor(value + 0.5));
}
// ========== Integer Property Functions ==========
/**
 * Count how many integer variables currently have integral values.
 * A value is considered integral if its distance to the nearest integer
 * is within the tableau's precision tolerance.
 *
 * @returns Number of integer variables with integral current values.
 */
function countIntegerValues() {
    let count = 0;
    const width = this.width;
    const matrix = this.matrix;
    const rhsColumn = this.rhsColumn;
    for (let r = 1; r < this.height; r += 1) {
        const variable = this.variablesPerIndex[this.varIndexByRow[r]];
        if (variable !== undefined && variable.isInteger) {
            const value = matrix[r * width + rhsColumn];
            if (integerDistance(value) < this.precision) {
                count += 1;
            }
        }
    }
    return count;
}
/**
 * Check if all integer variables have integral values within precision.
 *
 * @returns True if the current solution satisfies all integrality constraints.
 */
function isIntegral$1() {
    const width = this.width;
    const matrix = this.matrix;
    const rhsColumn = this.rhsColumn;
    const integerVariables = this.model.integerVariables;
    const nIntegerVars = integerVariables.length;
    // Cache array reference for faster access in hot loop
    const rowByVarIndex = this.rowByVarIndex;
    const precision = this.precision;
    for (let v = 0; v < nIntegerVars; v++) {
        const varIndex = integerVariables[v].index;
        const row = rowByVarIndex[varIndex];
        if (row !== -1) {
            // Judge the actual value, as strong branching does: with column
            // bounds the stored value is shifted or complemented.
            const value = toActual(this, varIndex, matrix[row * width + rhsColumn]);
            if (integerDistance(value) > precision) {
                return false;
            }
        }
    }
    return true;
}
/**
 * Compute a measure of total fractionality across all integer variables.
 *
 * The "volume" is the product of fractional values. Used to evaluate cutting
 * plane effectiveness: a decreasing volume indicates the LP relaxation is
 * tightening toward integrality.
 *
 * @param ignoreIntegerValues - If true, skip already-integral variables (don't return 0 early).
 * @returns Product of fractional variable values, or 0 if all are integral.
 */
function computeFractionalVolume(ignoreIntegerValues) {
    let volume = -1;
    const width = this.width;
    const matrix = this.matrix;
    const rhsColumn = this.rhsColumn;
    const height = this.height;
    // Cache array references for faster access in hot loop
    const variablesPerIndex = this.variablesPerIndex;
    const varIndexByRow = this.varIndexByRow;
    const precision = this.precision;
    for (let r = 1; r < height; r += 1) {
        const variable = variablesPerIndex[varIndexByRow[r]];
        if (variable !== undefined && variable.isInteger) {
            const value = matrix[r * width + rhsColumn];
            const distance = Math.abs(value);
            if (Math.min(distance - Math.floor(distance), Math.floor(distance + 1)) < precision) {
                if (ignoreIntegerValues !== true) {
                    return 0;
                }
            }
            else if (volume === -1) {
                volume = distance;
            }
            else {
                volume *= distance;
            }
        }
    }
    return volume === -1 ? 0 : volume;
}
// ========== Branching Variable Selection ==========
/**
 * Select the integer variable with the most fractional value for branching.
 *
 * This is the default branching strategy. Picks the variable whose current
 * value is farthest from the nearest integer (closest to 0.5 fractionality),
 * creating the most balanced branching.
 *
 * @returns The selected variable's index and value, or nulls if all are integral.
 */
function getMostFractionalVar() {
    let biggestFraction = 0;
    let selectedVarIndex = null;
    let selectedVarValue = 0;
    const width = this.width;
    const matrix = this.matrix;
    const rhsColumn = this.rhsColumn;
    const integerVars = this.model.integerVariables;
    const nIntegerVars = integerVars.length;
    // Cache array reference for faster access in hot loop
    const rowByVarIndex = this.rowByVarIndex;
    for (let v = 0; v < nIntegerVars; v += 1) {
        const varIndex = integerVars[v].index;
        const row = rowByVarIndex[varIndex];
        if (row !== -1) {
            // Branching bounds are set on actual values (stored values are
            // shifted or complemented images when column bounds are active).
            const varValue = toActual(this, varIndex, matrix[row * width + rhsColumn]);
            const fraction = integerDistance(varValue);
            if (fraction > biggestFraction) {
                biggestFraction = fraction;
                selectedVarIndex = varIndex;
                selectedVarValue = varValue;
            }
        }
    }
    return { index: selectedVarIndex, value: selectedVarValue };
}
/**
 * Select the fractional integer variable with the lowest objective coefficient.
 *
 * Alternative branching strategy that prioritizes variables with less
 * objective impact, potentially leading to smaller objective degradation
 * in child nodes.
 *
 * @returns The selected variable's index and value, or nulls if all are integral.
 */
function getFractionalVarWithLowestCost() {
    let highestCost = Infinity;
    let selectedVarIndex = null;
    let selectedVarValue = null;
    const width = this.width;
    const matrix = this.matrix;
    const rhsColumn = this.rhsColumn;
    const integerVars = this.model.integerVariables;
    const nIntegerVars = integerVars.length;
    for (let v = 0; v < nIntegerVars; v += 1) {
        const variable = integerVars[v];
        const varIndex = variable.index;
        const varRow = this.rowByVarIndex[varIndex];
        if (varRow !== -1) {
            const varValue = matrix[varRow * width + rhsColumn];
            if (integerDistance(varValue) > this.precision && variable.cost < highestCost) {
                highestCost = variable.cost;
                selectedVarIndex = varIndex;
                selectedVarValue = varValue;
            }
        }
    }
    return { index: selectedVarIndex, value: selectedVarValue };
}

/** Global flag to enable/disable debug logging. Set to true during development. */
/**
 * Print the current tableau state to console for debugging.
 *
 * Outputs the complete matrix in a formatted table showing:
 * - Variable names along the top (non-basic) and right side (basic)
 * - Cost row (objective function reduced costs)
 * - Constraint rows with RHS values
 * - Optional objective reduced costs (if hierarchical optimization)
 * - Current feasibility and evaluation
 *
 * @param message - Label to display above the tableau output.
 * @param force - If true, print even when DEBUG_ENABLED is false.
 * @returns The tableau instance for chaining.
 */
function log(message, force) {
    if (!force) {
        return this;
    }
    // eslint-disable-next-line no-console
    console.log("****", message, "****");
    // eslint-disable-next-line no-console
    console.log("Nb Variables", this.width - 1);
    // eslint-disable-next-line no-console
    console.log("Nb Constraints", this.height - 1);
    // console.log("Variable Ids", this.variablesPerIndex);
    // eslint-disable-next-line no-console
    console.log("Basic Indexes", this.varIndexByRow);
    // eslint-disable-next-line no-console
    console.log("Non Basic Indexes", this.varIndexByCol);
    // eslint-disable-next-line no-console
    console.log("Rows", this.rowByVarIndex);
    // eslint-disable-next-line no-console
    console.log("Cols", this.colByVarIndex);
    const digitPrecision = 5;
    const matrix = this.matrix;
    const width = this.width;
    let varNameRowString = "";
    const spacePerColumn = [" "];
    let j;
    let c;
    let varIndex;
    let varName;
    let varNameLength;
    let valueSpace;
    let nameSpace;
    for (c = 1; c < this.width; c += 1) {
        varIndex = this.varIndexByCol[c];
        const variable = this.variablesPerIndex[varIndex];
        if (variable === undefined) {
            varName = "c" + varIndex;
        }
        else {
            varName = variable.id;
        }
        varNameLength = varName.length;
        valueSpace = " ";
        nameSpace = "\t";
        if (varNameLength > 5) {
            valueSpace += " ";
        }
        else {
            nameSpace += "\t";
        }
        spacePerColumn[c] = valueSpace;
        varNameRowString += nameSpace + varName;
    }
    // eslint-disable-next-line no-console
    console.log(varNameRowString);
    let signSpace;
    const costRowOffset = this.costRowIndex * width;
    let firstRowString = "\t";
    for (j = 1; j < this.width; j += 1) {
        signSpace = "\t";
        firstRowString += signSpace;
        firstRowString += spacePerColumn[j];
        firstRowString += matrix[costRowOffset + j].toFixed(digitPrecision);
    }
    signSpace = "\t";
    firstRowString += signSpace + spacePerColumn[0] + matrix[costRowOffset].toFixed(digitPrecision);
    // eslint-disable-next-line no-console
    console.log(firstRowString + "\tZ");
    for (let r = 1; r < this.height; r += 1) {
        const rowOffset = r * width;
        let rowString = "\t";
        for (c = 1; c < this.width; c += 1) {
            signSpace = "\t";
            rowString +=
                signSpace + spacePerColumn[c] + matrix[rowOffset + c].toFixed(digitPrecision);
        }
        signSpace = "\t";
        rowString += signSpace + spacePerColumn[0] + matrix[rowOffset].toFixed(digitPrecision);
        varIndex = this.varIndexByRow[r];
        const variable = this.variablesPerIndex[varIndex];
        if (variable === undefined) {
            varName = "c" + varIndex;
        }
        else {
            varName = variable.id;
        }
        // eslint-disable-next-line no-console
        console.log(rowString + "\t" + varName);
    }
    // eslint-disable-next-line no-console
    console.log("");
    const nOptionalObjectives = this.optionalObjectives.length;
    if (nOptionalObjectives > 0) {
        // eslint-disable-next-line no-console
        console.log("    Optional objectives:");
        for (let o = 0; o < nOptionalObjectives; o += 1) {
            const reducedCosts = this.optionalObjectives[o].reducedCosts;
            let reducedCostsString = "";
            for (j = 1; j < this.width; j += 1) {
                signSpace = reducedCosts[j] < 0 ? "" : " ";
                reducedCostsString += signSpace;
                reducedCostsString += spacePerColumn[j];
                reducedCostsString += reducedCosts[j].toFixed(digitPrecision);
            }
            signSpace = reducedCosts[0] < 0 ? "" : " ";
            reducedCostsString +=
                signSpace + spacePerColumn[0] + reducedCosts[0].toFixed(digitPrecision);
            // eslint-disable-next-line no-console
            console.log(reducedCostsString + " z" + o);
        }
    }
    // eslint-disable-next-line no-console
    console.log("Feasible?", this.feasible);
    // eslint-disable-next-line no-console
    console.log("evaluation", this.evaluation);
    return this;
}

/**
 * @file src/tableau/tableau.ts
 * @description Core Tableau class for the simplex algorithm
 *
 * The Tableau represents the LP problem in matrix form and provides:
 * - Matrix storage using Float64Array for numerical precision
 * - Variable and constraint index management
 * - Simplex operations (via bound function imports)
 * - Branch-and-cut integration for MIP solving
 * - Save/restore for backtracking during B&B
 */
/**
 * Factory for OptionalObjective instances.
 * @param priority - Priority level (lower = higher priority).
 * @param nColumns - Number of columns to allocate for reduced costs.
 * @param reducedCosts - Initial reduced costs (copied if provided).
 */
function createOptionalObjective(priority, nColumns, reducedCosts) {
    return {
        priority,
        reducedCosts: reducedCosts ? reducedCosts.slice() : new Array(nColumns).fill(0),
        copy() {
            return createOptionalObjective(this.priority, this.reducedCosts.length, this.reducedCosts);
        },
    };
}
/**
 * Core simplex tableau data structure.
 *
 * Stores the LP problem in matrix form (Float64Array for numerical precision)
 * and provides methods for simplex operations, branch-and-cut, and dynamic
 * model modification. Each row represents a basic variable; each column
 * represents a non-basic variable. The first row is the cost (objective) row;
 * the first column is the RHS column.
 *
 * This class delegates its method implementations to separate modules
 * (simplex, cutting-strategies, backup, etc.) for maintainability.
 */
class Tableau {
    /**
     * @param precision - Numerical tolerance for zero/integrality tests (default: 1e-8).
     * @param branchAndCutService - Custom B&C strategy (default: basic best-first).
     */
    constructor(precision = 1e-8, branchAndCutService) {
        /** The model this tableau was built from (null until setModel is called). */
        this.model = null;
        /** Flat row-major matrix storage. Element at (row, col) is matrix[row * width + col]. */
        this.matrix = new Float64Array(0);
        /** Number of columns (non-basic variables + RHS column). */
        this.width = 0;
        /** Number of rows (basic variables + cost row). */
        this.height = 0;
        /** Row index of the objective function (always 0). */
        this.costRowIndex = 0;
        /** Column index of the RHS values (always 0). */
        this.rhsColumn = 0;
        /** Lookup table: internal variable index -> Variable object. */
        this.variablesPerIndex = [];
        /** Set of variable indices that are unrestricted (may be negative). */
        this.unrestrictedVars = {};
        /** Whether the current solution is feasible. Set to false by phase 1 if no BFS found. */
        this.feasible = true;
        /** Current objective function value (negated internally for minimization). */
        this.evaluation = 0;
        /** Total simplex iterations performed across all phases. */
        this.simplexIters = 0;
        /** Maps row index -> variable index of the basic variable in that row. */
        this.varIndexByRow = [];
        /** Maps column index -> variable index of the non-basic variable in that column. */
        this.varIndexByCol = [];
        /** Maps variable index -> row index (-1 if non-basic). */
        this.rowByVarIndex = [];
        /** Maps variable index -> column index (-1 if basic). */
        this.colByVarIndex = [];
        /** Secondary objectives sorted by priority (for hierarchical optimization). */
        this.optionalObjectives = [];
        /** Lookup: priority level -> optional objective. */
        this.objectivesByPriority = {};
        /** Alias for objectivesByPriority (legacy compatibility). */
        this.optionalObjectivePerPriority = {};
        /** Saved tableau state for branch-and-cut restoration. */
        this.savedState = null;
        /** Pivots performed so far (deterministic work measure for branch-and-cut). */
        this.pivotCount = 0;
        /**
         * When positive, a dual phase 1 from a dual-feasible basis stops after
         * this many iterations and reports its objective (a valid bound) with
         * iterationLimited set. Used by strong branching, which only needs bounds.
         */
        this.dualIterationLimit = 0;
        /** Whether the last simplex() stopped at dualIterationLimit. */
        this.iterationLimited = false;
        /**
         * Row equilibration factor per constraint (indexed by the constraint's
         * slack variable index; absent means 1). Each constraint row is stored
         * multiplied by a power of two that brings its largest coefficient near
         * 1, so the slack is measured on a comparable scale to the structurals
         * and the fixed tolerances mean the same thing on every row.
         */
        this.rowScale = new Float64Array(0);
        /** True once any column bound has been set (see bounds.ts). */
        this.hasBounds = false;
        /** A column bound from the model had an empty range (lb > ub). */
        this.hasEmptyColumnBound = false;
        /**
         * Per variable index (dense, allocated on first use; see bounds.ts):
         * x = boundOffset + boundSign * stored, stored in [0, boundRange],
         * actual bounds [boundLower, boundUpper].
         */
        this.boundOffset = new Float64Array(0);
        this.boundSign = new Float64Array(0);
        this.boundRange = new Float64Array(0);
        this.boundLower = new Float64Array(0);
        this.boundUpper = new Float64Array(0);
        /** Pool of recycled variable/constraint indices. */
        this.availableIndexes = [];
        /** Next fresh index to assign (when pool is empty). */
        this.lastElementIndex = 0;
        /** All decision variables in column order. */
        this.variables = [];
        /** Total number of variable/constraint indices allocated. */
        this.nVars = 0;
        /** Whether the problem is bounded (set to false if unbounded ray detected). */
        this.bounded = true;
        /** Index of the unbounded variable (if bounded is false). */
        this.unboundedVarIndex = null;
        /** Number of B&B nodes explored in the last branchAndCut call. */
        this.branchAndCutIterations = 0;
        /** Best possible objective value (LP relaxation at root). */
        this.bestPossibleEval = 0;
        /** Starting column for partial pricing sweep in phase 2. */
        this.pricingBatchStart = 1;
        /** Batch size for partial pricing (0 = auto-compute based on problem size). */
        this.pricingBatchSize = 0;
        this.precision = precision;
        this.branchAndCutService = branchAndCutService !== null && branchAndCutService !== void 0 ? branchAndCutService : createBranchAndCutService();
    }
    // ========== Core Simplex Operations ==========
    /** Run two-phase simplex to find the optimal LP solution. */
    simplex() {
        simplex.call(this);
        return this;
    }
    /** Phase 1: Find a basic feasible solution. @returns Pivot iteration count. */
    phase1() {
        return phase1.call(this);
    }
    /** Phase 2: Optimize the objective. @returns Pivot iteration count. */
    phase2() {
        return phase2.call(this);
    }
    /**
     * Dual simplex for warm-starting after adding bound constraints.
     * Use when solution is dual feasible but may be primal infeasible.
     * @returns Number of iterations, or -1 if dual infeasible
     */
    dualSimplex() {
        return dualSimplex.call(this);
    }
    /**
     * Perform a single simplex pivot.
     * @param pivotRowIndex - Row of the leaving variable.
     * @param pivotColumnIndex - Column of the entering variable.
     */
    pivot(pivotRowIndex, pivotColumnIndex) {
        pivot.call(this, pivotRowIndex, pivotColumnIndex);
    }
    /** Detect pivot cycles in a history of (leaving, entering) pairs. */
    checkForCycles(varIndexes) {
        return checkForCycles.call(this, varIndexes);
    }
    // ========== Integer/MIP Properties ==========
    /** Count how many integer variables currently have integral values. */
    countIntegerValues() {
        return countIntegerValues.call(this);
    }
    /** Check if all integer variables have integral values within precision. */
    isIntegral() {
        return isIntegral$1.call(this);
    }
    /**
     * Compute sum of fractionalities of integer variables.
     * @param ignoreIntegerValues - If true, skip variables that are already integral.
     * @returns Total fractional volume (0 = all integral).
     */
    computeFractionalVolume(ignoreIntegerValues) {
        return computeFractionalVolume.call(this, ignoreIntegerValues);
    }
    // ========== Cutting Strategies ==========
    /** Add bound constraints and grow the tableau as needed. */
    addCutConstraints(branchingCuts) {
        addCutConstraints.call(this, branchingCuts);
    }
    /** Apply MIR cuts to all fractional integer rows. */
    applyMIRCuts() {
        applyMIRCuts.call(this);
    }
    /** Add a lower-bound MIR cut from the given row. @returns True if cut was added. */
    addLowerBoundMIRCut(rowIndex) {
        return addLowerBoundMIRCut.call(this, rowIndex);
    }
    /** Add an upper-bound MIR cut from the given row. @returns True if cut was added. */
    addUpperBoundMIRCut(rowIndex) {
        return addUpperBoundMIRCut.call(this, rowIndex);
    }
    // ========== Branching Strategies ==========
    /** Find the integer variable with the most fractional current value. */
    getMostFractionalVar() {
        return getMostFractionalVar.call(this);
    }
    /** Find the fractional integer variable with the lowest objective cost. */
    getFractionalVarWithLowestCost() {
        return getFractionalVarWithLowestCost.call(this);
    }
    // ========== Dynamic Modification ==========
    /** Pivot a variable into the basis. @returns Its new row index. */
    putInBase(varIndex) {
        return putInBase.call(this, varIndex);
    }
    /** Pivot a variable out of the basis. @returns Its new column index. */
    takeOutOfBase(varIndex) {
        return takeOutOfBase.call(this, varIndex);
    }
    /** Read variable values from the matrix into Variable.value. */
    updateVariableValues() {
        updateVariableValues.call(this);
    }
    /** Update a constraint's RHS in the active tableau. */
    updateRightHandSide(constraint, difference) {
        updateRightHandSide.call(this, constraint, difference);
    }
    /** Update a variable's coefficient in a constraint. */
    updateConstraintCoefficient(constraint, variable, difference) {
        updateConstraintCoefficient.call(this, constraint, variable, difference);
    }
    /** Update a variable's objective coefficient. */
    updateCost(variable, difference) {
        updateCost.call(this, variable, difference);
    }
    /** Add a new constraint row to the tableau. */
    addConstraint(constraint) {
        addConstraint.call(this, constraint);
    }
    /** Remove a constraint row from the tableau. */
    removeConstraint(constraint) {
        removeConstraint.call(this, constraint);
    }
    /** Add a new variable column to the tableau. */
    addVariable(variable) {
        addVariable.call(this, variable);
    }
    /** Remove a variable column from the tableau. */
    removeVariable(variable) {
        removeVariable.call(this, variable);
    }
    // ========== Backup/Restore ==========
    /** Create a deep copy of this tableau's mutable state. */
    copy() {
        return copy.call(this);
    }
    /** Snapshot the current state for later restoration. */
    save() {
        save.call(this);
    }
    /** Restore the tableau to its previously saved state. */
    restore() {
        restore.call(this);
    }
    /** Capture the current node's LP state (see backup.snapshot). */
    snapshot(reuse = null) {
        return snapshot.call(this, reuse);
    }
    /** Load a node LP state captured by snapshot(). */
    loadSnapshot(snap) {
        loadSnapshot.call(this, snap);
    }
    // ========== Debug ==========
    /** Print the tableau matrix to console for debugging. */
    log(message) {
        log.call(this, message);
        return this;
    }
    // ========== Branch and Cut ==========
    /** Apply branch cuts and re-solve the LP relaxation. */
    applyCuts(branchingCuts) {
        this.branchAndCutService.applyCuts(this, branchingCuts);
    }
    /** Run branch-and-cut to find an integer-optimal solution. */
    branchAndCut() {
        this.branchAndCutService.branchAndCut(this);
    }
    // ========== Solution ==========
    /**
     * Solve the problem: run B&C for MIP or simplex for LP, then extract the solution.
     * @returns The complete solution object.
     */
    solve() {
        var _a, _b;
        if (this.hasEmptyColumnBound) {
            this.feasible = false;
            return this.getSolution();
        }
        if (((_b = (_a = this.model) === null || _a === void 0 ? void 0 : _a.getNumberOfIntegerVariables()) !== null && _b !== void 0 ? _b : 0) > 0) {
            this.branchAndCut();
        }
        else {
            this.simplex();
        }
        this.updateVariableValues();
        return this.getSolution();
    }
    /** Build a Solution or MilpSolution from the current tableau state. */
    getSolution() {
        var _a, _b, _c;
        const evaluation = ((_a = this.model) === null || _a === void 0 ? void 0 : _a.isMinimization) === true ? this.evaluation : -this.evaluation;
        if (((_c = (_b = this.model) === null || _b === void 0 ? void 0 : _b.getNumberOfIntegerVariables()) !== null && _c !== void 0 ? _c : 0) > 0) {
            return new MilpSolution(this, evaluation, this.feasible, this.bounded, this.branchAndCutIterations);
        }
        else {
            return new Solution(this, evaluation, this.feasible, this.bounded);
        }
    }
    // ========== Initialization ==========
    /**
     * Register or update a secondary (optional) objective at the given priority.
     * @param priority - Priority level (lower = optimized first).
     * @param column - Column index for the reduced cost entry.
     * @param cost - Reduced cost value for this variable in this objective.
     */
    setOptionalObjective(priority, column, cost) {
        let objectiveForPriority = this.objectivesByPriority[priority];
        if (objectiveForPriority === undefined) {
            const nColumns = Math.max(this.width, column + 1);
            objectiveForPriority = createOptionalObjective(priority, nColumns);
            this.objectivesByPriority[priority] = objectiveForPriority;
            this.optionalObjectivePerPriority[priority] = objectiveForPriority;
            this.optionalObjectives.push(objectiveForPriority);
            this.optionalObjectives.sort((a, b) => a.priority - b.priority);
        }
        objectiveForPriority.reducedCosts[column] = cost;
    }
    /**
     * Allocate and initialize the tableau's matrix and index arrays.
     * Called by setModel; should not be called directly.
     *
     * @param width - Number of columns (variables + 1).
     * @param height - Number of rows (constraints + 1).
     * @param variables - All decision variables.
     * @param unrestrictedVars - Set of unrestricted variable indices.
     */
    initialize(width, height, variables, unrestrictedVars) {
        this.variables = variables;
        this.unrestrictedVars = unrestrictedVars;
        this.width = width;
        this.height = height;
        this.matrix = allocMatrix(width * height, width);
        this.varIndexByRow = new Array(this.height);
        this.varIndexByCol = new Array(this.width);
        this.varIndexByRow[0] = -1;
        this.varIndexByCol[0] = -1;
        this.nVars = width + height - 2;
        this.rowByVarIndex = new Array(this.nVars);
        this.colByVarIndex = new Array(this.nVars);
        this.lastElementIndex = this.nVars;
    }
    /** Populate the matrix with objective coefficients and constraint data from the model. */
    _resetMatrix() {
        if (this.model === null) {
            throw new Error("[Tableau._resetMatrix] Model not set");
        }
        const matrix = this.matrix;
        const width = this.width;
        const variables = this.model.variables;
        const constraints = this.model.constraints;
        const nVars = variables.length;
        const nConstraints = constraints.length;
        const coeff = this.model.isMinimization === true ? -1 : 1;
        for (let v = 0; v < nVars; v += 1) {
            const variable = variables[v];
            const priority = variable.priority;
            const cost = coeff * variable.cost;
            if (priority === 0) {
                matrix[v + 1] = cost;
            }
            else {
                this.setOptionalObjective(priority, v + 1, cost);
            }
            const varIndex = variables[v].index;
            this.rowByVarIndex[varIndex] = -1;
            this.colByVarIndex[varIndex] = v + 1;
            this.varIndexByCol[v + 1] = varIndex;
        }
        this.rowScale = new Float64Array(this.nVars);
        let rowIndex = 1;
        for (let c = 0; c < nConstraints; c += 1) {
            const constraint = constraints[c];
            const scale = equilibrationScale(constraint.terms);
            this.rowScale[constraint.index] = scale;
            const constraintIndex = constraint.index;
            this.rowByVarIndex[constraintIndex] = rowIndex;
            this.colByVarIndex[constraintIndex] = -1;
            this.varIndexByRow[rowIndex] = constraintIndex;
            const terms = constraint.terms;
            const nTerms = terms.length;
            const rowOffset = rowIndex * width;
            rowIndex++;
            const sign = constraint.isUpperBound ? scale : -scale;
            for (let t = 0; t < nTerms; t += 1) {
                const term = terms[t];
                const column = this.colByVarIndex[term.variable.index];
                matrix[rowOffset + column] = sign * term.coefficient;
            }
            matrix[rowOffset] = sign * constraint.rhs;
        }
    }
    /**
     * Initialize the tableau from a Model instance.
     * Allocates the matrix and populates it with the model's data.
     * @param model - The optimization model to load.
     * @returns This tableau for chaining.
     */
    setModel(model) {
        this.model = model;
        const width = model.nVariables + 1;
        const height = model.nConstraints + 1;
        this.initialize(width, height, model.variables, model.unrestrictedVariables);
        this._resetMatrix();
        if (model.columnBounds.size > 0)
            ensureBoundCapacity(this, this.lastElementIndex);
        this.hasEmptyColumnBound = false;
        for (const [variable, bound] of model.columnBounds) {
            // An empty range (lb > ub) cannot be stored; the model is infeasible.
            if (!setVariableBounds(this, variable.index, bound.lb, bound.ub)) {
                this.hasEmptyColumnBound = true;
            }
        }
        return this;
    }
    /** Allocate a new variable/constraint index (reuses from pool if available). */
    getNewElementIndex() {
        if (this.availableIndexes.length > 0) {
            return this.availableIndexes.pop();
        }
        const index = this.lastElementIndex;
        this.lastElementIndex += 1;
        return index;
    }
    /** Compute the fraction of non-zero entries in the matrix (for sparsity analysis). */
    density() {
        let density = 0;
        const matrix = this.matrix;
        const width = this.width;
        for (let r = 0; r < this.height; r++) {
            const rowOffset = r * width;
            for (let c = 0; c < width; c++) {
                if (matrix[rowOffset + c] !== 0) {
                    density += 1;
                }
            }
        }
        return density / (this.height * this.width);
    }
    /** Read the objective value from the matrix, round to precision, and store in this.evaluation. */
    setEvaluation() {
        const roundingCoeff = Math.round(1 / this.precision);
        const evaluation = this.matrix[this.costRowIndex * this.width + this.rhsColumn];
        const roundedEvaluation = Math.round((Number.EPSILON + evaluation) * roundingCoeff) / roundingCoeff;
        this.evaluation = roundedEvaluation;
        if (this.simplexIters === 0) {
            this.bestPossibleEval = roundedEvaluation;
        }
    }
}
/**
 * Power of two that brings a row's largest absolute coefficient into [0.5, 1).
 * Powers of two scale exactly in binary floating point, so equilibration adds
 * no rounding error of its own.
 */
function equilibrationScale(terms) {
    let largest = 0;
    for (let t = 0; t < terms.length; t++) {
        const magnitude = Math.abs(terms[t].coefficient);
        if (magnitude > largest)
            largest = magnitude;
    }
    if (!(largest > 0) || !Number.isFinite(largest))
        return 1;
    return Math.pow(2, -Math.ceil(Math.log2(largest)));
}

const EPS = 1e-9;
const isIntegral = (value) => Math.abs(value - Math.round(value)) < EPS;
/**
 * Ids marked integer in `ints` or `binaries`. A flag set to false or 0
 * (`ints: { x: false }`) leaves the variable continuous, as in loadJson.
 */
function integerIds(model) {
    const ids = new Set();
    for (const flags of [model.ints, model.binaries]) {
        for (const [id, flag] of Object.entries(flags !== null && flags !== void 0 ? flags : {}))
            if (flag)
                ids.add(id);
    }
    return ids;
}
/** Ids of continuous variables that can be treated as integer. */
function findImpliedIntegers(model) {
    var _a, _b, _c;
    const implied = new Set();
    const variables = model.variables;
    const constraints = ((_a = model.constraints) !== null && _a !== void 0 ? _a : {});
    const integers = integerIds(model);
    const unrestricted = (_b = model.unrestricted) !== null && _b !== void 0 ? _b : {};
    const objective = model.optimize;
    if (!Object.keys(variables).some((id) => !integers.has(id) && !unrestricted[id])) {
        return implied; // no continuous candidates
    }
    // Terms of each constraint.
    const rows = new Map();
    for (const [variableId, coefficients] of Object.entries(variables)) {
        for (const [key, coefficient] of Object.entries(coefficients)) {
            if (key === objective || !(key in constraints) || coefficient === 0)
                continue;
            let row = rows.get(key);
            if (row === undefined)
                rows.set(key, (row = []));
            row.push([variableId, coefficient]);
        }
    }
    for (const [variableId, coefficients] of Object.entries(variables)) {
        if (integers.has(variableId) || unrestricted[variableId])
            continue;
        let appears = false;
        let ok = true;
        for (const [key, own] of Object.entries(coefficients)) {
            if (key === objective || !(key in constraints) || own === 0)
                continue;
            appears = true;
            const bound = constraints[key];
            for (const value of [bound.min, bound.max, bound.equal]) {
                if (value !== undefined && !isIntegral(value / own))
                    ok = false;
            }
            for (const [other, coefficient] of (_c = rows.get(key)) !== null && _c !== void 0 ? _c : []) {
                if (other === variableId)
                    continue;
                if (!integers.has(other) || !isIntegral(coefficient / own)) {
                    ok = false;
                    break;
                }
            }
            if (!ok)
                break;
        }
        if (appears && ok)
            implied.add(variableId);
    }
    return implied;
}
/**
 * Ids of continuous variables that take integral values at some optimal
 * solution once the integer variables are fixed, by total unimodularity.
 *
 * Fixpoint over a candidate set S (continuous, not free): a row holding two
 * or more S variables must give them all the same coefficient magnitude k,
 * with integer variables' coefficients and the bounds integral multiples of
 * k, and each S variable may appear in at most one such row. A row holding
 * exactly one S variable must satisfy the single-variable rule above (it is
 * then an integral bound once the integers are fixed). Any row that also
 * holds a continuous variable outside S disqualifies its S variables.
 *
 * With the integers fixed, the rows shared between S variables form a matrix
 * with at most one +-1 per column (after scaling by k), which is totally
 * unimodular, and every other row is an integral bound, so the polyhedron of
 * S is integral and a linear objective has an integral optimal vertex.
 * Facility location is the typical case: sum_j y_ij = 1 and y_ij <= z_j.
 *
 * Unlike findImpliedIntegers, these are not meant for branching (there can
 * be many, and they follow the integers); they let branch-and-cut round the
 * objective bound when all objective coefficients are integral.
 */
function findIntegralContinuous(model) {
    var _a, _b, _c, _d;
    const variables = model.variables;
    const constraints = ((_a = model.constraints) !== null && _a !== void 0 ? _a : {});
    const integers = integerIds(model);
    const unrestricted = (_b = model.unrestricted) !== null && _b !== void 0 ? _b : {};
    const objective = model.optimize;
    // Only worth computing when it can decide objective integrality: every
    // objective coefficient integral and some continuous variable costed.
    let costedContinuous = false;
    for (const [variableId, coefficients] of Object.entries(variables)) {
        const cost = (_c = coefficients[objective]) !== null && _c !== void 0 ? _c : 0;
        if (cost === 0)
            continue;
        if (!Number.isInteger(cost))
            return new Set();
        if (!integers.has(variableId))
            costedContinuous = true;
    }
    if (!costedContinuous)
        return new Set();
    const rows = new Map();
    for (const [variableId, coefficients] of Object.entries(variables)) {
        for (const [key, coefficient] of Object.entries(coefficients)) {
            if (key === objective || !(key in constraints) || coefficient === 0)
                continue;
            let row = rows.get(key);
            if (row === undefined)
                rows.set(key, (row = []));
            row.push([variableId, coefficient]);
        }
    }
    const candidates = new Set();
    for (const variableId of Object.keys(variables)) {
        if (!integers.has(variableId) && !unrestricted[variableId])
            candidates.add(variableId);
    }
    const boundsIntegral = (key, k) => {
        const bound = constraints[key];
        return [bound.min, bound.max, bound.equal].every((value) => value === undefined || isIntegral(value / k));
    };
    let changed = true;
    while (changed) {
        changed = false;
        const sharedRows = new Map();
        const drop = (ids) => {
            for (const id of ids)
                if (candidates.delete(id))
                    changed = true;
        };
        for (const [key, terms] of rows) {
            const continuous = terms.filter(([id]) => !integers.has(id));
            if (continuous.length === 0)
                continue;
            if (continuous.some(([id]) => !candidates.has(id))) {
                drop(continuous.map(([id]) => id));
                continue;
            }
            const k = Math.abs(continuous[0][1]);
            const ok = continuous.every(([, a]) => Math.abs(a) === k) &&
                boundsIntegral(key, k) &&
                terms.every(([id, a]) => !integers.has(id) || isIntegral(a / k));
            if (!ok) {
                drop(continuous.map(([id]) => id));
                continue;
            }
            if (continuous.length >= 2) {
                for (const [id] of continuous)
                    sharedRows.set(id, ((_d = sharedRows.get(id)) !== null && _d !== void 0 ? _d : 0) + 1);
            }
        }
        for (const [id, count] of sharedRows)
            if (count > 1)
                drop([id]);
    }
    for (const id of [...candidates]) {
        if (!Object.keys(variables[id]).some((key) => rows.has(key)))
            candidates.delete(id);
    }
    return candidates;
}

/**
 * Probing: Temporarily fix binary variables and propagate to find implications.
 * If fixing x=0 causes infeasibility, then x must be 1 (and vice versa).
 * If both x=0 and x=1 imply y has same bound, that bound is valid.
 */
/**
 * Lower bound of a variable with no tightened bound recorded: 0, or
 * -Infinity for an unrestricted variable.
 */
function defaultLower(model, variable) {
    return model.unrestrictedVariables[variable.index] === true ? -Infinity : 0;
}
/**
 * Coefficient tightening for knapsack-like constraints.
 * If a coefficient is larger than the remaining capacity, reduce it.
 */
function tightenCoefficients(model, result) {
    var _a, _b, _c, _d, _e, _f, _g;
    let changed = false;
    for (const constraint of model.constraints) {
        if (result.removedConstraints.has(constraint))
            continue;
        if (!constraint.isUpperBound)
            continue; // Only for <= constraints
        // Calculate min activity (all variables at their lower bounds)
        let minActivity = 0;
        for (const term of constraint.terms) {
            if (result.fixedVariables.has(term.variable)) {
                minActivity += term.coefficient * result.fixedVariables.get(term.variable);
            }
            else {
                const bounds = (_a = result.tightenedBounds.get(term.variable)) !== null && _a !== void 0 ? _a : {};
                if (term.coefficient === 0)
                    continue;
                const lower = (_b = bounds.lower) !== null && _b !== void 0 ? _b : defaultLower(model, term.variable);
                if (term.coefficient > 0) {
                    minActivity += term.coefficient * lower;
                }
                else {
                    const upper = (_c = bounds.upper) !== null && _c !== void 0 ? _c : Infinity;
                    minActivity += term.coefficient * upper;
                }
            }
        }
        // For each variable, check if coefficient can be tightened
        const slack = constraint.rhs - minActivity;
        if (slack < 0)
            continue; // Constraint may be infeasible
        for (const term of constraint.terms) {
            if (result.fixedVariables.has(term.variable))
                continue;
            if (!term.variable.isInteger)
                continue;
            if (term.coefficient <= 0)
                continue;
            const bounds = (_d = result.tightenedBounds.get(term.variable)) !== null && _d !== void 0 ? _d : {};
            const lower = (_e = bounds.lower) !== null && _e !== void 0 ? _e : defaultLower(model, term.variable);
            const upper = (_f = bounds.upper) !== null && _f !== void 0 ? _f : 1;
            // For binary variables: if coeff > slack, can reduce to slack
            if (lower >= -0.5 && upper <= 1.5) {
                const effectiveCoeff = term.coefficient * (upper - lower);
                if (effectiveCoeff > slack + 1e-6) {
                    // Could tighten coefficient - but we don't modify the model
                    // Instead, derive an upper bound on the variable
                    const impliedUpper = lower + slack / term.coefficient;
                    if (impliedUpper < upper - 1e-6) {
                        const current = (_g = result.tightenedBounds.get(term.variable)) !== null && _g !== void 0 ? _g : {};
                        if (current.upper === undefined || impliedUpper < current.upper) {
                            result.tightenedBounds.set(term.variable, {
                                ...current,
                                upper: impliedUpper,
                            });
                            result.stats.boundsTightened++;
                            changed = true;
                        }
                    }
                }
            }
        }
    }
    return changed;
}
/**
 * Detect redundant constraints using activity bounds.
 * If max activity <= RHS for <= constraint, it's redundant.
 */
function removeRedundantConstraints(model, result) {
    var _a, _b, _c;
    let changed = false;
    for (const constraint of model.constraints) {
        if (result.removedConstraints.has(constraint))
            continue;
        // Calculate activity bounds
        let minActivity = 0;
        let maxActivity = 0;
        for (const term of constraint.terms) {
            const fixed = result.fixedVariables.get(term.variable);
            if (fixed !== undefined) {
                minActivity += term.coefficient * fixed;
                maxActivity += term.coefficient * fixed;
                continue;
            }
            const bounds = (_a = result.tightenedBounds.get(term.variable)) !== null && _a !== void 0 ? _a : {};
            if (term.coefficient === 0)
                continue;
            const lower = (_b = bounds.lower) !== null && _b !== void 0 ? _b : defaultLower(model, term.variable);
            const upper = (_c = bounds.upper) !== null && _c !== void 0 ? _c : Infinity;
            if (term.coefficient > 0) {
                minActivity += term.coefficient * lower;
                maxActivity += term.coefficient * (upper === Infinity ? 1e10 : upper);
            }
            else {
                minActivity += term.coefficient * (upper === Infinity ? 1e10 : upper);
                maxActivity += term.coefficient * lower;
            }
        }
        // Check redundancy
        if (constraint.isUpperBound) {
            // <= constraint is redundant if max activity <= RHS
            if (maxActivity <= constraint.rhs + 1e-6) {
                result.removedConstraints.add(constraint);
                result.stats.constraintsRemoved++;
                changed = true;
            }
            // Infeasible if min activity > RHS
            if (minActivity > constraint.rhs + 1e-6) {
                result.isInfeasible = true;
                return false;
            }
        }
        else {
            // >= constraint is redundant if min activity >= RHS
            if (minActivity >= constraint.rhs - 1e-6) {
                result.removedConstraints.add(constraint);
                result.stats.constraintsRemoved++;
                changed = true;
            }
            // Infeasible if max activity < RHS
            if (maxActivity < constraint.rhs - 1e-6) {
                result.isInfeasible = true;
                return false;
            }
        }
    }
    return changed;
}
/**
 * Presolve reductions for Mixed Integer Programs.
 * Based on techniques from COIN-OR CBC, CPLEX, and Gurobi.
 *
 * Key techniques:
 * 1. Fixed variable removal
 * 2. Singleton row detection
 * 3. Bound tightening
 * 4. Redundant constraint removal
 * 5. Probing (for binary variables)
 * 6. Coefficient tightening
 */
function presolve(model) {
    var _a, _b;
    const result = {
        fixedVariables: new Map(),
        removedConstraints: new Set(),
        tightenedBounds: new Map(),
        isInfeasible: false,
        stats: {
            variablesFixed: 0,
            constraintsRemoved: 0,
            boundsTightened: 0,
        },
    };
    // Multiple passes for propagation
    let changed = true;
    let passes = 0;
    const maxPasses = 5;
    while (changed && passes < maxPasses) {
        changed = false;
        passes++;
        // Pass 1: Singleton rows - constraints with single variable
        for (const constraint of model.constraints) {
            if (result.removedConstraints.has(constraint))
                continue;
            let activeTermsLength = 0;
            let activeTerm = constraint.terms[0];
            for (const term of constraint.terms) {
                // A zero coefficient adds nothing to the row, so it must not
                // count as an active term (dividing rhs by it gives ±Infinity/NaN).
                if (term.coefficient !== 0 && !result.fixedVariables.has(term.variable)) {
                    activeTermsLength++;
                    activeTerm = term;
                    if (activeTermsLength > 1) {
                        break;
                    }
                }
            }
            if (activeTermsLength === 0) {
                // All variables fixed - check feasibility
                let lhs = 0;
                for (const term of constraint.terms) {
                    const fixedVal = result.fixedVariables.get(term.variable);
                    if (fixedVal !== undefined) {
                        lhs += term.coefficient * fixedVal;
                    }
                }
                const satisfied = constraint.isUpperBound
                    ? lhs <= constraint.rhs + 1e-6
                    : lhs >= constraint.rhs - 1e-6;
                if (!satisfied) {
                    result.isInfeasible = true;
                    return result;
                }
                result.removedConstraints.add(constraint);
                result.stats.constraintsRemoved++;
                changed = true;
            }
            else if (activeTermsLength === 1) {
                // Singleton row - can fix or tighten bounds
                const term = activeTerm;
                const variable = term.variable;
                const coeff = term.coefficient;
                // Calculate RHS adjustment for fixed variables
                let rhsAdj = constraint.rhs;
                for (const t of constraint.terms) {
                    if (t.variable !== variable) {
                        const fixedVal = result.fixedVariables.get(t.variable);
                        if (fixedVal !== undefined) {
                            rhsAdj -= t.coefficient * fixedVal;
                        }
                    }
                }
                const bound = rhsAdj / coeff;
                if (constraint.isUpperBound) {
                    // x <= bound (if coeff > 0) or x >= bound (if coeff < 0)
                    if (coeff > 0) {
                        // Upper bound
                        const current = result.tightenedBounds.get(variable);
                        if ((current === null || current === void 0 ? void 0 : current.upper) === undefined || bound < current.upper) {
                            result.tightenedBounds.set(variable, {
                                ...current,
                                upper: bound,
                            });
                            result.stats.boundsTightened++;
                            changed = true;
                        }
                    }
                    else {
                        // Lower bound (coefficient is negative)
                        const current = result.tightenedBounds.get(variable);
                        if ((current === null || current === void 0 ? void 0 : current.lower) === undefined || bound > current.lower) {
                            result.tightenedBounds.set(variable, {
                                ...current,
                                lower: bound,
                            });
                            result.stats.boundsTightened++;
                            changed = true;
                        }
                    }
                }
                result.removedConstraints.add(constraint);
                result.stats.constraintsRemoved++;
            }
        }
        // Pass 2: Check for fixed variables from bounds
        for (const [variable, bounds] of result.tightenedBounds) {
            if (result.fixedVariables.has(variable))
                continue;
            if (bounds.lower !== undefined && bounds.upper !== undefined) {
                if (bounds.lower > bounds.upper + 1e-6) {
                    result.isInfeasible = true;
                    return result;
                }
                if (Math.abs(bounds.lower - bounds.upper) < 1e-6) {
                    // Variable is fixed
                    let fixedValue = bounds.lower;
                    // If integer, round to nearest integer
                    if (variable.isInteger) {
                        fixedValue = Math.round(fixedValue);
                    }
                    result.fixedVariables.set(variable, fixedValue);
                    result.stats.variablesFixed++;
                    changed = true;
                }
            }
            // Binary variables with lower bound >= 0.5 are fixed to 1
            if (variable.isInteger && bounds.lower !== undefined && bounds.lower >= 0.5) {
                const upperBound = (_a = bounds.upper) !== null && _a !== void 0 ? _a : Infinity;
                if (upperBound <= 1.5) {
                    result.fixedVariables.set(variable, 1);
                    result.stats.variablesFixed++;
                    changed = true;
                }
            }
            // Binary variables with upper bound <= 0.5 are fixed to 0
            if (variable.isInteger && bounds.upper !== undefined && bounds.upper <= 0.5) {
                const lowerBound = (_b = bounds.lower) !== null && _b !== void 0 ? _b : defaultLower(model, variable);
                if (lowerBound >= -0.5) {
                    result.fixedVariables.set(variable, 0);
                    result.stats.variablesFixed++;
                    changed = true;
                }
            }
        }
        // Pass 3: Remove redundant constraints using activity bounds
        if (removeRedundantConstraints(model, result)) {
            changed = true;
        }
        if (result.isInfeasible)
            return result;
        // Pass 4: Coefficient tightening for knapsack-like constraints
        if (tightenCoefficients(model, result)) {
            changed = true;
        }
        // Pass 5: Probing for binary variables (disabled - needs more work on equality constraints)
        // TODO: Fix probing to handle equality constraints correctly
        // if (passes <= 2 && model.integerVariables.length > 0) {
        //     const probeLimit = Math.min(50, model.integerVariables.length);
        //     if (probe(model, result, probeLimit)) {
        //         changed = true;
        //     }
        //     if (result.isInfeasible) return result;
        // }
    }
    return result;
}

/**
 * @file src/model.ts
 * @description Model class for LP/MIP problem representation
 *
 * Provides the programmatic API for building optimization problems:
 * - Add variables with costs and integer constraints
 * - Define constraints (<=, >=, =) with coefficients
 * - Load problems from JSON model definitions
 * - Dynamic model modification after initialization
 *
 * The Model converts high-level problem definitions into the internal
 * Tableau representation used by the simplex algorithm.
 */
/**
 * High-level representation of an optimization problem.
 *
 * Provides a programmatic API for building LP/MIP problems:
 * - Add variables with costs, integer constraints, and priorities
 * - Define constraints (<=, >=, =) with coefficients
 * - Load problems from JSON model definitions
 * - Dynamically modify models after initialization
 *
 * The Model converts high-level definitions into the internal Tableau
 * representation used by the simplex algorithm.
 *
 * @example
 * ```ts
 * const model = new Model();
 * const x = model.addVariable(3, "x");
 * const y = model.addVariable(5, "y");
 * model.smallerThan(10).addTerm(1, x).addTerm(2, y);
 * const solution = model.solve();
 * ```
 */
class Model {
    /**
     * @param precision - Numerical tolerance for the tableau (default: 1e-8).
     * @param name - Optional model name.
     * @param branchAndCutService - Custom B&C strategy for MIP solving.
     */
    constructor(precision, name, branchAndCutService) {
        /** Column bounds (from single-variable JSON constraints and binaries), applied by the tableau. */
        this.columnBounds = new Map();
        /**
         * Continuous variables integral at some optimum once the integers are
         * fixed (implied-integers.ts). Used only to recognize an integral
         * objective, never for branching.
         */
        this.integralContinuous = new Set();
        /**
         * Continuous variables treated as integer because they are implied
         * integer (implied-integers.ts). Cut separators may treat them as
         * continuous again (relaxing integrality keeps cuts valid).
         */
        this.impliedIntegers = new Set();
        /** Bounds collected by id while loading JSON, before variables exist. */
        this.pendingColumnBounds = new Map();
        /** Whether binaries get a column bound instead of an upper-bound row. */
        this.binariesAsColumnBounds = false;
        /** Search tuning: best-bound jump interval (see options.bestBoundEvery). */
        this.bestBoundEvery = 100;
        /** Search tuning: guided diving (see options.guidedDive). */
        this.guidedDive = false;
        /** Search tuning: long root cut loop (see options.aggressiveRootCuts). */
        this.aggressiveRootCuts = false;
        this.tableau = new Tableau(precision, branchAndCutService);
        this.name = name;
        this.variables = [];
        this.integerVariables = [];
        this.unrestrictedVariables = {};
        this.constraints = [];
        this.nConstraints = 0;
        this.nVariables = 0;
        this.isMinimization = true;
        this.tableauInitialized = false;
        this.relaxationIndex = 1;
        this.useMIRCuts = false;
        this.checkForCycles = false;
        // Collect diagnostic messages for debugging without console output
        this.messages = [];
        this.availableIndexes = [];
        this.lastElementIndex = 0;
        this.usePresolve = true;
        this.presolveExplicitlyConfigured = false;
        this.presolveResult = null;
    }
    /** Set the optimization direction to minimization. */
    minimize() {
        this.isMinimization = true;
        return this;
    }
    /** Set the optimization direction to maximization. */
    maximize() {
        this.isMinimization = false;
        return this;
    }
    /** Allocate a new element index, reusing from pool if available. */
    _getNewElementIndex() {
        if (this.availableIndexes.length > 0) {
            return this.availableIndexes.pop();
        }
        const index = this.lastElementIndex;
        this.lastElementIndex += 1;
        return index;
    }
    /** Register a constraint with the model and propagate to tableau if initialized. */
    _addConstraint(constraint) {
        const slackVariable = constraint.slack;
        this.tableau.variablesPerIndex[slackVariable.index] = slackVariable;
        this.constraints.push(constraint);
        this.nConstraints += 1;
        if (this.tableauInitialized === true) {
            this.tableau.addConstraint(constraint);
        }
    }
    /**
     * Create a <= (upper bound) constraint.
     * @param rhs - The upper bound value.
     * @returns The new constraint (add terms via .addTerm()).
     */
    smallerThan(rhs) {
        const constraint = new Constraint(rhs, true, this.tableau.getNewElementIndex(), this);
        this._addConstraint(constraint);
        return constraint;
    }
    /**
     * Create a >= (lower bound) constraint.
     * @param rhs - The lower bound value.
     * @returns The new constraint (add terms via .addTerm()).
     */
    greaterThan(rhs) {
        const constraint = new Constraint(rhs, false, this.tableau.getNewElementIndex(), this);
        this._addConstraint(constraint);
        return constraint;
    }
    /**
     * Create an equality constraint (implemented as paired upper + lower bounds).
     * @param rhs - The equality value.
     * @returns An Equality wrapping both bounds (add terms via .addTerm()).
     */
    equal(rhs) {
        const constraintUpper = new Constraint(rhs, true, this.tableau.getNewElementIndex(), this);
        this._addConstraint(constraintUpper);
        const constraintLower = new Constraint(rhs, false, this.tableau.getNewElementIndex(), this);
        this._addConstraint(constraintLower);
        return new Equality(constraintUpper, constraintLower);
    }
    /**
     * Add a decision variable to the model.
     *
     * @param cost - Objective function coefficient (default: 0).
     * @param id - Unique identifier (default: auto-generated).
     * @param isInteger - If true, the variable is restricted to integer values.
     * @param isUnrestricted - If true, the variable may be negative.
     * @param priority - Priority level for hierarchical optimization.
     * @returns The newly created Variable instance.
     */
    addVariable(cost, id, isInteger, isUnrestricted, priority) {
        if (typeof priority === "string") {
            switch (priority) {
                case "required":
                    priority = 0;
                    break;
                case "strong":
                    priority = 1;
                    break;
                case "medium":
                    priority = 2;
                    break;
                case "weak":
                    priority = 3;
                    break;
                default:
                    priority = 0;
                    break;
            }
        }
        const varIndex = this.tableau.getNewElementIndex();
        const identifier = id !== null && id !== void 0 ? id : "v" + varIndex;
        const normalizedCost = cost !== null && cost !== void 0 ? cost : 0;
        const normalizedPriority = priority !== null && priority !== void 0 ? priority : 0;
        let variable;
        if (isInteger) {
            const integerVariable = new IntegerVariable(identifier, normalizedCost, varIndex, normalizedPriority);
            this.integerVariables.push(integerVariable);
            variable = integerVariable;
        }
        else {
            variable = new Variable(identifier, normalizedCost, varIndex, normalizedPriority);
        }
        this.variables.push(variable);
        this.tableau.variablesPerIndex[varIndex] = variable;
        if (isUnrestricted) {
            this.unrestrictedVariables[varIndex] = true;
        }
        this.nVariables += 1;
        if (this.tableauInitialized === true) {
            this.tableau.addVariable(variable);
        }
        return variable;
    }
    /** Remove a single constraint from the model and propagate to tableau. */
    _removeConstraint(constraint) {
        const idx = this.constraints.indexOf(constraint);
        if (idx === -1) {
            // eslint-disable-next-line no-console
            console.warn("[Model.removeConstraint] Constraint not present in model");
            return;
        }
        this.constraints.splice(idx, 1);
        this.nConstraints -= 1;
        if (this.tableauInitialized === true) {
            this.tableau.removeConstraint(constraint);
        }
        if (constraint.relaxation) {
            this.removeVariable(constraint.relaxation);
        }
    }
    /**
     * Remove a constraint or equality from the model.
     * For equalities, removes both the upper and lower bound constraints.
     *
     * @param constraint - The Constraint or Equality to remove.
     * @returns This model for chaining.
     */
    removeConstraint(constraint) {
        if (constraint.isEquality) {
            const equalityConstraint = constraint;
            this._removeConstraint(equalityConstraint.upperBound);
            this._removeConstraint(equalityConstraint.lowerBound);
        }
        else {
            this._removeConstraint(constraint);
        }
        return this;
    }
    /**
     * Remove a variable from the model.
     * @param variable - The variable to remove.
     * @returns This model for chaining, or void if variable not found.
     */
    removeVariable(variable) {
        const idx = this.variables.indexOf(variable);
        if (idx === -1) {
            // eslint-disable-next-line no-console
            console.warn("[Model.removeVariable] Variable not present in model");
            return;
        }
        this.variables.splice(idx, 1);
        if (this.tableauInitialized === true) {
            this.tableau.removeVariable(variable);
        }
        return this;
    }
    /**
     * Update a constraint's RHS in the live tableau.
     * @param constraint - The constraint to update.
     * @param difference - Amount to subtract from the current RHS.
     */
    updateRightHandSide(constraint, difference) {
        if (this.tableauInitialized === true) {
            this.tableau.updateRightHandSide(constraint, difference);
        }
        return this;
    }
    /**
     * Update a variable's coefficient in a constraint in the live tableau.
     * @param constraint - The constraint being modified.
     * @param variable - The variable whose coefficient is changing.
     * @param difference - Amount to add to the current coefficient.
     */
    updateConstraintCoefficient(constraint, variable, difference) {
        if (this.tableauInitialized === true) {
            this.tableau.updateConstraintCoefficient(constraint, variable, difference);
        }
        return this;
    }
    /**
     * Change a variable's objective coefficient.
     * @param cost - New objective coefficient value.
     * @param variable - The variable to update.
     */
    setCost(cost, variable) {
        let difference = cost - variable.cost;
        if (this.isMinimization === false) {
            difference = -difference;
        }
        variable.cost = cost;
        this.tableau.updateCost(variable, difference);
        return this;
    }
    /**
     * Load a problem from the JSON model definition format.
     *
     * Parses constraints, variables, integer/binary flags, and solver options
     * from the JSON structure. Supports equality constraints (via paired bounds),
     * soft constraints (weight/priority), and binary variable upper bounds.
     *
     * @param jsonModel - The JSON model definition.
     * @returns This model for chaining.
     */
    loadJson(jsonModel) {
        var _a;
        this.isMinimization = jsonModel.opType !== "max";
        const variables = jsonModel.variables;
        const constraints = jsonModel.constraints;
        const constraintsMin = {};
        const constraintsMax = {};
        // Instantiating constraints
        const constraintIds = Object.keys(constraints);
        const nConstraintIds = constraintIds.length;
        const columnBoundRows = this.collectColumnBounds(jsonModel);
        for (let c = 0; c < nConstraintIds; c += 1) {
            const constraintId = constraintIds[c];
            if (columnBoundRows.has(constraintId)) {
                continue;
            }
            const constraint = constraints[constraintId];
            const equal = constraint.equal;
            const weight = constraint.weight;
            const priority = constraint.priority;
            const relaxed = weight !== undefined || priority !== undefined;
            let lowerBound;
            let upperBound;
            if (equal === undefined) {
                const min = constraint.min;
                if (min !== undefined) {
                    lowerBound = this.greaterThan(min);
                    constraintsMin[constraintId] = lowerBound;
                    if (relaxed) {
                        lowerBound.relax(weight, priority);
                    }
                }
                const max = constraint.max;
                if (max !== undefined) {
                    upperBound = this.smallerThan(max);
                    constraintsMax[constraintId] = upperBound;
                    if (relaxed) {
                        upperBound.relax(weight, priority);
                    }
                }
            }
            else {
                lowerBound = this.greaterThan(equal);
                constraintsMin[constraintId] = lowerBound;
                upperBound = this.smallerThan(equal);
                constraintsMax[constraintId] = upperBound;
                const equality = new Equality(lowerBound, upperBound);
                if (relaxed) {
                    equality.relax(weight, priority);
                }
            }
        }
        const variableIds = Object.keys(variables);
        const nVariables = variableIds.length;
        // Parse solver options
        this.tolerance = jsonModel.tolerance || 0;
        if (jsonModel.timeout) {
            this.timeout = jsonModel.timeout;
        }
        // Options object takes precedence over top-level properties
        if (jsonModel.options) {
            if (jsonModel.options.timeout) {
                this.timeout = jsonModel.options.timeout;
            }
            if (this.tolerance === 0) {
                this.tolerance = jsonModel.options.tolerance || 0;
            }
            if (typeof jsonModel.options.bestBoundEvery === "number" &&
                jsonModel.options.bestBoundEvery >= 1) {
                this.bestBoundEvery = Math.floor(jsonModel.options.bestBoundEvery);
            }
            if (jsonModel.options.guidedDive === true) {
                this.guidedDive = true;
            }
            if (jsonModel.options.aggressiveRootCuts === true) {
                this.aggressiveRootCuts = true;
            }
            if (jsonModel.options.useMIRCuts) {
                this.useMIRCuts = jsonModel.options.useMIRCuts;
            }
            if (typeof jsonModel.options.exitOnCycles !== "undefined") {
                this.checkForCycles = jsonModel.options.exitOnCycles;
            }
            if (jsonModel.options.keep_solutions) {
                this.keep_solutions = jsonModel.options.keep_solutions;
            }
            else {
                this.keep_solutions = false;
            }
            if (jsonModel.options.presolve !== undefined) {
                this.usePresolve = jsonModel.options.presolve;
                this.presolveExplicitlyConfigured = true;
            }
        }
        const integerVarIds = jsonModel.ints || {};
        const binaryVarIds = jsonModel.binaries || {};
        // On the column-bounds path, continuous variables bounded only by
        // integer rows are treated as integer (see implied-integers.ts).
        const impliedIntegers = this.binariesAsColumnBounds
            ? findImpliedIntegers(jsonModel)
            : new Set();
        this.impliedIntegers = impliedIntegers;
        this.integralContinuous = this.binariesAsColumnBounds
            ? findIntegralContinuous(jsonModel)
            : new Set();
        const unrestrictedVarIds = jsonModel.unrestricted || {};
        // Instantiating variables and constraint terms
        const objectiveName = jsonModel.optimize;
        // Check if objectiveName exists as a coefficient key in any variable.
        // If not, and it matches a variable name, the user wants to optimize
        // that variable directly (implicit cost of 1).
        const objectiveIsAttribute = variableIds.some((id) => objectiveName in variables[id]);
        const objectiveIsVariable = !objectiveIsAttribute && variableIds.includes(objectiveName);
        for (let v = 0; v < nVariables; v += 1) {
            // Creation of the variables
            const variableId = variableIds[v];
            const variableConstraints = variables[variableId];
            const cost = objectiveIsVariable
                ? variableId === objectiveName
                    ? 1
                    : 0
                : variableConstraints[objectiveName] || 0;
            const isBinary = !!binaryVarIds[variableId];
            const isInteger = !!integerVarIds[variableId] || isBinary || impliedIntegers.has(variableId);
            const isUnrestricted = !!unrestrictedVarIds[variableId];
            const variable = this.addVariable(cost, variableId, isInteger, isUnrestricted);
            const columnBound = this.pendingColumnBounds.get(variableId);
            if (columnBound !== undefined) {
                this.columnBounds.set(variable, columnBound);
            }
            if (isBinary) {
                if (this.binariesAsColumnBounds) {
                    const bound = (_a = this.columnBounds.get(variable)) !== null && _a !== void 0 ? _a : { lb: 0, ub: Infinity };
                    this.columnBounds.set(variable, { lb: bound.lb, ub: Math.min(bound.ub, 1) });
                }
                else {
                    // Creating an upperbound constraint for this variable
                    this.smallerThan(1).addTerm(1, variable);
                }
            }
            const constraintNames = Object.keys(variableConstraints);
            for (let c = 0; c < constraintNames.length; c += 1) {
                const constraintName = constraintNames[c];
                if (constraintName === objectiveName) {
                    continue;
                }
                const coefficient = variableConstraints[constraintName];
                const constraintMin = constraintsMin[constraintName];
                if (constraintMin !== undefined) {
                    constraintMin.addTerm(coefficient, variable);
                }
                const constraintMax = constraintsMax[constraintName];
                if (constraintMax !== undefined) {
                    constraintMax.addTerm(coefficient, variable);
                }
            }
        }
        return this;
    }
    /**
     * Find JSON constraints that touch a single variable and can become
     * column bounds instead of tableau rows (HiGHS and other solvers do this
     * in presolve; here it shrinks the dense tableau). Records the bounds in
     * pendingColumnBounds (by variable id) and returns the constraint ids to
     * skip. Disabled whenever something still reads raw tableau rows: MIR
     * cuts, the enhanced/incremental branch-and-cut services, soft
     * constraints, or unrestricted integer variables.
     */
    collectColumnBounds(jsonModel) {
        var _a, _b, _c, _d, _e, _f, _g;
        const skip = new Set();
        this.pendingColumnBounds = new Map();
        this.binariesAsColumnBounds = false;
        const options = (_a = jsonModel.options) !== null && _a !== void 0 ? _a : {};
        if (options.useMIRCuts ||
            options.nodeSelection ||
            options.branching ||
            options.useIncremental) {
            return skip;
        }
        const constraints = jsonModel.constraints;
        for (const id of Object.keys(constraints)) {
            const bound = constraints[id];
            if (bound.weight !== undefined || bound.priority !== undefined)
                return skip;
        }
        const unrestricted = (_b = jsonModel.unrestricted) !== null && _b !== void 0 ? _b : {};
        const integers = integerIds(jsonModel);
        // Bounds pay off through branching; on pure LPs the row form measured
        // faster (netlib scagr25 45ms vs 325ms), so LPs keep their rows.
        if (integers.size === 0)
            return skip;
        for (const id of integers) {
            if (unrestricted[id])
                return skip;
        }
        this.binariesAsColumnBounds = true;
        // Count terms per constraint (the objective key is not a constraint).
        const objectiveName = jsonModel.optimize;
        const terms = new Map();
        const variables = jsonModel.variables;
        for (const variableId of Object.keys(variables)) {
            const coefficients = variables[variableId];
            for (const key of Object.keys(coefficients)) {
                if (key === objectiveName || constraints[key] === undefined)
                    continue;
                const entry = terms.get(key);
                if (entry === undefined) {
                    terms.set(key, { variableId, coefficient: coefficients[key], count: 1 });
                }
                else {
                    entry.count++;
                }
            }
        }
        const bounds = new Map();
        const rowsByVariable = new Map();
        for (const [constraintId, term] of terms) {
            if (term.count !== 1 || term.coefficient === 0 || unrestricted[term.variableId])
                continue;
            const bound = constraints[constraintId];
            const a = term.coefficient;
            let lb = 0;
            let ub = Infinity;
            const min = (_c = bound.equal) !== null && _c !== void 0 ? _c : bound.min;
            const max = (_d = bound.equal) !== null && _d !== void 0 ? _d : bound.max;
            if (min !== undefined) {
                if (a > 0)
                    lb = Math.max(lb, min / a);
                else
                    ub = Math.min(ub, min / a);
            }
            if (max !== undefined) {
                if (a > 0)
                    ub = Math.min(ub, max / a);
                else
                    lb = Math.max(lb, max / a);
            }
            const current = (_e = bounds.get(term.variableId)) !== null && _e !== void 0 ? _e : { lb: 0, ub: Infinity };
            bounds.set(term.variableId, {
                lb: Math.max(current.lb, lb),
                ub: Math.min(current.ub, ub),
            });
            const rows = (_f = rowsByVariable.get(term.variableId)) !== null && _f !== void 0 ? _f : [];
            rows.push(constraintId);
            rowsByVariable.set(term.variableId, rows);
        }
        const binaries = (_g = jsonModel.binaries) !== null && _g !== void 0 ? _g : {};
        for (const [variableId, bound] of bounds) {
            // Integer columns get integral bounds (3x >= 7 is x >= 3). Branch
            // and cut tests integrality on basic variables only, so a nonbasic
            // integer column resting at a fractional bound would be accepted
            // as integral.
            if (integers.has(variableId)) {
                if (binaries[variableId])
                    bound.ub = Math.min(bound.ub, 1);
                bound.lb = Math.ceil(bound.lb - 1e-9);
                bound.ub = Math.floor(bound.ub + 1e-9);
            }
            // Conflicting bounds (including a binary forced above 1) stay as
            // rows so infeasibility is detected normally.
            if (bound.lb > bound.ub)
                continue;
            this.pendingColumnBounds.set(variableId, bound);
            for (const constraintId of rowsByVariable.get(variableId))
                skip.add(constraintId);
        }
        return skip;
    }
    /** @returns The number of integer-constrained variables in this model. */
    getNumberOfIntegerVariables() {
        return this.integerVariables.length;
    }
    /**
     * Solve the optimization problem.
     *
     * Applies presolve reductions (if enabled), initializes the tableau,
     * and runs simplex (for LP) or branch-and-cut (for MIP).
     *
     * @returns The solution with objective value and variable assignments.
     */
    solve() {
        // Apply presolve to reduce problem size
        if (this.shouldRunPresolve() && this.presolveResult === null) {
            this.presolveResult = presolve(this);
            if (this.presolveResult.isInfeasible) {
                // Problem is infeasible - return early
                this.tableau.feasible = false;
                return this.tableau.getSolution();
            }
            // Apply fixed variables to constraints
            this.applyPresolveReductions(this.presolveResult);
        }
        // Setting tableau if not done
        if (this.tableauInitialized === false) {
            this.tableau.setModel(this);
            this.tableauInitialized = true;
        }
        return this.tableau.solve();
    }
    /**
     * Apply presolve reductions to the model.
     * Sets fixed variable values and removes redundant constraints.
     */
    applyPresolveReductions(result) {
        // Set fixed variable values. The cost stays: the variable and its rows
        // remain in the tableau, so zeroing it would drop cost * value from
        // the reported objective.
        for (const [variable, value] of result.fixedVariables) {
            variable.value = value;
        }
        // Note: We don't actually remove constraints/variables from the model
        // as that would require complex bookkeeping. Instead, the presolve
        // information is used to detect early infeasibility and fix variable values.
        // A more aggressive presolve would rebuild the model without fixed variables.
    }
    shouldRunPresolve() {
        if (!this.usePresolve) {
            return false;
        }
        if (this.presolveExplicitlyConfigured) {
            return true;
        }
        // Current presolve mostly records reductions instead of rebuilding a
        // smaller tableau. On large dense MIPs that makes it measurable overhead.
        // Count bounds converted from single-variable constraints too: they
        // were rows in the original model, which is what this size rule means.
        return !(this.integerVariables.length > 0 &&
            this.nVariables > 500 &&
            this.nConstraints + this.columnBounds.size > 500);
    }
    /** @returns Whether the last solve found a feasible solution. */
    isFeasible() {
        return this.tableau.feasible;
    }
    /** Snapshot the current tableau state for later restoration. */
    save() {
        this.tableau.save();
    }
    /** Restore the tableau to the previously saved state. */
    restore() {
        this.tableau.restore();
    }
    /**
     * Enable or disable Mixed Integer Rounding cuts.
     * @param useMIRCuts - Whether to apply MIR cuts during branch-and-cut.
     */
    activateMIRCuts(useMIRCuts) {
        this.useMIRCuts = useMIRCuts;
    }
    /**
     * Enable or disable cycle detection in the simplex algorithm.
     * @param debugCheckForCycles - Whether to check for pivot cycles.
     */
    debug(debugCheckForCycles) {
        this.checkForCycles = debugCheckForCycles;
    }
    /** Print the tableau to console for debugging. */
    log(message) {
        return this.tableau.log(message);
    }
}

/**
 * Common typos and their corrections for model properties.
 */
const PROPERTY_TYPOS = {
    optype: "opType",
    OpType: "opType",
    op_type: "opType",
    type: "opType",
    optimise: "optimize",
    Optimize: "optimize",
    objective: "optimize",
    constraint: "constraints",
    Constraints: "constraints",
    variable: "variables",
    Variables: "variables",
    vars: "variables",
    int: "ints",
    integers: "ints",
    Ints: "ints",
    binary: "binaries",
    Binaries: "binaries",
};
/**
 * Common typos for constraint properties.
 */
const CONSTRAINT_TYPOS = {
    minimum: "min",
    maximum: "max",
    Min: "min",
    Max: "max",
    eq: "equal",
    equals: "equal",
    Equal: "equal",
};
/**
 * Checks for common typos in model properties and logs warnings.
 *
 * This helps users identify issues like using 'optype' instead of 'opType'
 * which would cause the solver to silently use default behavior.
 */
function WarnOnTypos(model) {
    const modelKeys = Object.keys(model);
    // Check top-level property typos
    for (const key of modelKeys) {
        const correction = PROPERTY_TYPOS[key];
        if (correction) {
            console.warn(`[jsLPSolver] Warning: Model has '${key}' but expected '${correction}'. ` +
                `This may cause unexpected behavior.`);
        }
    }
    // Check for missing required properties
    if (!model.optimize && !modelKeys.some((k) => PROPERTY_TYPOS[k] === "optimize")) {
        console.warn(`[jsLPSolver] Warning: Model is missing 'optimize' property. ` +
            `The solver needs to know which attribute to optimize.`);
    }
    if (!model.opType && !modelKeys.some((k) => PROPERTY_TYPOS[k] === "opType")) {
        console.warn(`[jsLPSolver] Warning: Model is missing 'opType' property. ` +
            `Defaulting to 'max'. Use 'opType: "max"' or 'opType: "min"' to be explicit.`);
    }
    // Check constraint property typos
    if (model.constraints) {
        for (const [constraintName, constraint] of Object.entries(model.constraints)) {
            if (typeof constraint === "object" && constraint !== null) {
                for (const prop of Object.keys(constraint)) {
                    const correction = CONSTRAINT_TYPOS[prop];
                    if (correction) {
                        console.warn(`[jsLPSolver] Warning: Constraint '${constraintName}' has '${prop}' ` +
                            `but expected '${correction}'.`);
                    }
                }
            }
        }
    }
    return model;
}
/**
 * Renames objective attributes that conflict with constraint names.
 *
 * If the optimize attribute is also used as a constraint name, this function
 * creates a new random attribute name to avoid the collision.
 */
function CleanObjectiveAttributes(model) {
    let fakeAttr;
    let x;
    let z;
    if (typeof model.optimize === "string") {
        if (model.constraints[model.optimize]) {
            // Conflict: objective name matches a constraint name
            fakeAttr = Math.random();
            for (x in model.variables) {
                if (model.variables[x][model.optimize]) {
                    model.variables[x][fakeAttr] = model.variables[x][model.optimize];
                }
            }
            model.constraints[fakeAttr] = model.constraints[model.optimize];
            delete model.constraints[model.optimize];
            return model;
        }
        return model;
    }
    else {
        // Multi-objective case
        for (z in model.optimize) {
            if (model.constraints[z]) {
                if (model.constraints[z] === "equal") {
                    // Can't optimize an equality-constrained attribute
                    delete model.optimize[z];
                }
                else {
                    fakeAttr = Math.random();
                    for (x in model.variables) {
                        if (model.variables[x][z]) {
                            model.variables[x][fakeAttr] = model.variables[x][z];
                        }
                    }
                    model.constraints[fakeAttr] = model.constraints[z];
                    delete model.constraints[z];
                }
            }
        }
        return model;
    }
}

var validation = /*#__PURE__*/Object.freeze({
    __proto__: null,
    CleanObjectiveAttributes: CleanObjectiveAttributes,
    WarnOnTypos: WarnOnTypos
});

const External = {};

/**
 * Create a structured, JSON-friendly clone of the incoming model so we can
 * mutate it freely during the multi-objective solve without affecting callers.
 */
function cloneModel(model) {
    return JSON.parse(JSON.stringify(model));
}
function asPolyoptSolution(value) {
    if (value && typeof value === "object") {
        return value;
    }
    throw new Error("Polyopt requires the solver to return an object result.");
}
/**
 * Populate the solution object with synthetic values for any objective
 * attribute that is not a standalone variable by aggregating contributions
 * from the model's variables.
 */
function backfillObjectiveAttributes(solution, workingModel, objectiveKeys) {
    for (const attribute of objectiveKeys) {
        // Skip attributes that already exist as explicit variables.
        if (workingModel.variables[attribute]) {
            continue;
        }
        if (typeof solution[attribute] !== "number") {
            solution[attribute] = 0;
        }
        for (const [variableName, coefficients] of Object.entries(workingModel.variables)) {
            const variableContribution = coefficients[attribute];
            const solvedValue = solution[variableName];
            if (typeof variableContribution === "number" && typeof solvedValue === "number") {
                solution[attribute] += solvedValue * variableContribution;
            }
        }
    }
}
/**
 * Build a string key for a solution vector so we can detect identical vertices
 * (within a small rounding tolerance) and avoid double-counting them when
 * computing the midpoint.
 */
function buildVectorKey(solution, objectiveKeys) {
    const suffix = objectiveKeys
        .map((key) => {
        const value = solution[key];
        // Round to three decimals so tiny floating point differences do not
        // create distinct vector identifiers.
        return typeof value === "number" ? Math.round(value * 1000) / 1000 : 0;
    })
        .join("-");
    return `base-${suffix}`;
}
/**
 * Ensure each vertex object contains all attribute keys and capture the min/max
 * range for each objective across the Pareto set.
 */
function computeRanges(vertices) {
    var _a;
    const ranges = {};
    // First pass: establish keys and initial ranges from observed values.
    for (const vertex of vertices) {
        for (const [key, value] of Object.entries(vertex)) {
            if (typeof value !== "number") {
                continue;
            }
            const current = (_a = ranges[key]) !== null && _a !== void 0 ? _a : {
                min: Number.POSITIVE_INFINITY,
                max: Number.NEGATIVE_INFINITY,
            };
            ranges[key] = {
                min: Math.min(current.min, value),
                max: Math.max(current.max, value),
            };
        }
    }
    // Second pass: fill missing attributes with zero so all vertices are aligned
    // and ranges account for implicit zeros.
    for (const vertex of vertices) {
        for (const key of Object.keys(ranges)) {
            if (typeof vertex[key] !== "number") {
                vertex[key] = 0;
            }
            ranges[key].min = Math.min(ranges[key].min, vertex[key]);
            ranges[key].max = Math.max(ranges[key].max, vertex[key]);
        }
    }
    // Normalize any untouched ranges to zero so callers never see infinities.
    for (const [key, range] of Object.entries(ranges)) {
        if (!Number.isFinite(range.min)) {
            ranges[key] = { min: 0, max: 0 };
        }
    }
    return ranges;
}
/**
 * Solve a model with multiple objective functions using compromise programming.
 *
 * Algorithm:
 * 1. Optimize each objective independently to find Pareto-optimal vertices.
 * 2. Average the vertex values to compute a target midpoint.
 * 3. Solve a derived model with equality constraints at the midpoint.
 *
 * @param solver - A solver instance (or anything with a compatible `Solve` method).
 * @param model - The model with `optimize` as a `Record<string, ObjectiveDirection>`.
 * @returns Midpoint solution, all Pareto vertices, and min/max ranges per objective.
 * @throws If `optimize` has no keys or solver returns a non-object result.
 */
function Polyopt(solver, model) {
    const workingModel = cloneModel(model);
    const objectives = workingModel.optimize;
    const objectiveKeys = Object.keys(objectives);
    if (objectiveKeys.length === 0) {
        throw new Error("Multi-objective solve requires at least one objective definition.");
    }
    // We'll replace optimize/opType repeatedly, so start with a clean slate.
    const workingRecord = workingModel;
    delete workingRecord.optimize;
    delete workingRecord.opType;
    const aggregatedTargets = {};
    const uniqueVectors = new Set();
    const paretoVertices = [];
    for (const key of objectiveKeys) {
        aggregatedTargets[key] = 0;
    }
    for (const objectiveName of objectiveKeys) {
        // Configure the working model to focus solely on the current objective.
        workingModel.optimize = objectiveName;
        workingModel.opType = objectives[objectiveName];
        const solution = asPolyoptSolution(solver.Solve(workingModel, undefined, undefined, true));
        // Ensure attributes that are not explicit variables still get values we can compare.
        backfillObjectiveAttributes(solution, workingModel, objectiveKeys);
        const vectorKey = buildVectorKey(solution, objectiveKeys);
        if (uniqueVectors.has(vectorKey)) {
            continue;
        }
        uniqueVectors.add(vectorKey);
        for (const key of objectiveKeys) {
            const value = solution[key];
            if (typeof value === "number") {
                aggregatedTargets[key] += value;
            }
        }
        // Strip metadata so each Pareto vertex only contains value-bearing fields.
        const { feasible: _feasible, result: _result, bounded: _bounded, ...paretoPayload } = solution;
        paretoVertices.push(paretoPayload);
    }
    // Derive equality constraints that represent the averaged objective values.
    for (const key of objectiveKeys) {
        workingModel.constraints[key] = { equal: aggregatedTargets[key] / uniqueVectors.size };
    }
    // Add a synthetic objective so the solver has something concrete to maximize.
    const syntheticObjective = `cheater-${Math.random()}`;
    workingModel.optimize = syntheticObjective;
    workingModel.opType = "max";
    for (const variable of Object.values(workingModel.variables)) {
        variable[syntheticObjective] = 1;
    }
    const ranges = computeRanges(paretoVertices);
    const midpoint = asPolyoptSolution(solver.Solve(workingModel, undefined, undefined, true));
    return {
        midpoint,
        vertices: paretoVertices,
        ranges,
    };
}

function getDefaultExportFromCjs (x) {
	return x && x.__esModule && Object.prototype.hasOwnProperty.call(x, 'default') ? x['default'] : x;
}

/**
 * @file src/external/lpsolve/reformat.js
 * @description LP format conversion utilities
 *
 * Converts between jsLPSolver's JSON model format and the standard
 * LP file format used by lp_solve and other solvers:
 * - to_JSON: Parse LP text format into JSON model
 * - to_lpsolve: Convert JSON model to LP text format
 *
 * Supports objectives, constraints, integer/binary variables.
 */

/*global describe*/
/*global require*/
/*global module*/
/*global it*/
/*global console*/
/*global process*/
/*jshint -W083 */
/**
 * Parse LP format text into a JSON model definition.
 *
 * Supports objectives (max/min), inequality/equality constraints, integer
 * variables, binary variables, and unrestricted variables.
 *
 * @param {string|string[]} input - LP format text (string or array of lines).
 * @returns {object} JSON model definition compatible with solver.Solve().
 */
function to_JSON(input) {
    var rxo = {
            /* jshint ignore:start */
            is_blank: /^\W{0,}$/,
            is_objective: /(max|min)(imize){0,}\:/i,
            is_int: /^(?!\/\*)\W{0,}int/i,
            is_bin: /^(?!\/\*)\W{0,}bin/i,
            is_constraint: /(\>|\<){0,}\=/i,
            is_unrestricted: /^\S{0,}unrestricted/i,
            parse_lhs: /(\-|\+){0,1}\s{0,1}\d{0,}\.{0,}\d{0,}\s{0,}[A-Za-z]\S{0,}/gi,
            parse_rhs: /(\-|\+){0,1}\d{1,}\.{0,}\d{0,}\W{0,}\;{0,1}$/i,
            parse_dir: /(\>|\<){0,}\=/gi,
            parse_int: /[^\s|^\,]+/gi,
            parse_bin: /[^\s|^\,]+/gi,
            get_num: /(\-|\+){0,1}(\W|^)\d+\.{0,1}\d{0,}/g,
            get_word: /[A-Za-z].*/,
            /* jshint ignore:end */
        },
        model = {
            opType: "",
            optimize: "_obj",
            constraints: {},
            variables: {},
        },
        constraints = {
            ">=": "min",
            "<=": "max",
            "=": "equal",
        },
        tmp = "",
        ary = null,
        hldr = "",
        hldr2 = "",
        constraint = "",
        rhs = 0;

    // Handle input if its coming
    // to us as a hard string
    // instead of as an array of
    // strings
    if (typeof input === "string") {
        input = input.split("\n");
    }

    // Start iterating over the rows
    // to see what all we have
    for (var i = 0; i < input.length; i++) {
        constraint = "__" + i;

        // Get the string we're working with
        tmp = input[i];

        // Reset the array
        ary = null;

        // Test to see if we're the objective
        if (rxo.is_objective.test(tmp)) {
            // Set up in model the opType
            model.opType = tmp.match(/(max|min)/gi)[0];

            // Pull apart lhs
            ary = tmp
                .match(rxo.parse_lhs)
                .map(function (d) {
                    return d.replace(/\s+/, "");
                })
                .slice(1);

            // *** STEP 1 *** ///
            // Get the variables out
            ary.forEach(function (d) {
                // Get the number if its there
                hldr = d.match(rxo.get_num);

                // If it isn't a number, it might
                // be a standalone variable
                if (hldr === null) {
                    if (d.substr(0, 1) === "-") {
                        hldr = -1;
                    } else {
                        hldr = 1;
                    }
                } else {
                    hldr = hldr[0];
                }

                hldr = parseFloat(hldr);

                // Get the variable type
                hldr2 = d.match(rxo.get_word)[0].replace(/\;$/, "");

                // Make sure the variable is in the model
                model.variables[hldr2] = model.variables[hldr2] || {};
                model.variables[hldr2]._obj = hldr;
            });
            ////////////////////////////////////
        } else if (rxo.is_int.test(tmp)) {
            // Get the array of ints
            ary = tmp.match(rxo.parse_int).slice(1);

            // Since we have an int, our model should too
            model.ints = model.ints || {};

            ary.forEach(function (d) {
                d = d.replace(";", "");
                model.ints[d] = 1;
            });
            ////////////////////////////////////
        } else if (rxo.is_bin.test(tmp)) {
            // Get the array of bins
            ary = tmp.match(rxo.parse_bin).slice(1);

            // Since we have an binary, our model should too
            model.binaries = model.binaries || {};

            ary.forEach(function (d) {
                d = d.replace(";", "");
                model.binaries[d] = 1;
            });
            ////////////////////////////////////
        } else if (rxo.is_constraint.test(tmp)) {
            var separatorIndex = tmp.indexOf(":");
            var constraintExpression = separatorIndex === -1 ? tmp : tmp.slice(separatorIndex + 1);

            // Pull apart lhs
            ary = constraintExpression.match(rxo.parse_lhs).map(function (d) {
                return d.replace(/\s+/, "");
            });

            // *** STEP 1 *** ///
            // Get the variables out
            ary.forEach(function (d) {
                // Get the number if its there
                hldr = d.match(rxo.get_num);

                if (hldr === null) {
                    if (d.substr(0, 1) === "-") {
                        hldr = -1;
                    } else {
                        hldr = 1;
                    }
                } else {
                    hldr = hldr[0];
                }

                hldr = parseFloat(hldr);

                // Get the variable name
                hldr2 = d.match(rxo.get_word)[0];

                // Make sure the variable is in the model
                model.variables[hldr2] = model.variables[hldr2] || {};
                model.variables[hldr2][constraint] = hldr;
            });

            // *** STEP 2 *** ///
            // Get the RHS out
            rhs = parseFloat(tmp.match(rxo.parse_rhs)[0]);

            // *** STEP 3 *** ///
            // Get the Constrainer out
            tmp = constraints[tmp.match(rxo.parse_dir)[0]];
            model.constraints[constraint] = model.constraints[constraint] || {};
            model.constraints[constraint][tmp] = rhs;
            ////////////////////////////////////
        } else if (rxo.is_unrestricted.test(tmp)) {
            // Get the array of unrestricted
            ary = tmp.match(rxo.parse_int).slice(1);

            // Since we have an int, our model should too
            model.unrestricted = model.unrestricted || {};

            ary.forEach(function (d) {
                d = d.replace(";", "");
                model.unrestricted[d] = 1;
            });
        }
    }
    return model;
}

/**
 * Convert a JSON model definition to LP format text.
 *
 * Generates the objective line, constraint lines (with proper <=, >=, = operators),
 * integer variable declarations, and unrestricted variable declarations.
 *
 * @param {object} model - The JSON model definition.
 * @returns {string} LP format text suitable for lp_solve.
 * @throws {Error} If model is null/undefined.
 */
function from_JSON(model) {
    // Make sure we at least have a model
    if (!model) {
        throw new Error("Solver requires a model to operate on");
    }

    var output = "",
        lookup = {
            max: "<=",
            min: ">=",
            equal: "=",
        },
        rxClean = new RegExp("[^A-Za-z0-9_\[\{\}\/\.\&\#\$\%\~\'\@\^]", "gi");

    // Build the objective statement

    if (model.opType) {
        output += model.opType + ":";

        // Iterate over the variables
        for (var x in model.variables) {
            // Give each variable a self of 1 unless
            // it exists already
            model.variables[x][x] = model.variables[x][x] ? model.variables[x][x] : 1;

            // Does our objective exist here?
            if (model.variables[x][model.optimize]) {
                output += " " + model.variables[x][model.optimize] + " " + x.replace(rxClean, "_");
            }
        }
    } else {
        output += "max:";
    }

    // Add some closure to our line thing
    output += ";\n\n";

    // And now... to iterate over the constraints
    for (var xx in model.constraints) {
        for (var y in model.constraints[xx]) {
            if (typeof lookup[y] !== "undefined") {
                for (var z in model.variables) {
                    // Does our Constraint exist here?
                    if (typeof model.variables[z][xx] !== "undefined") {
                        output += " " + model.variables[z][xx] + " " + z.replace(rxClean, "_");
                    }
                }
                // Add the constraint type and value...

                output += " " + lookup[y] + " " + model.constraints[xx][y];
                output += ";\n";
            }
        }
    }

    // Are there any ints?
    if (model.ints) {
        output += "\n\n";
        for (var xxx in model.ints) {
            output += "int " + xxx.replace(rxClean, "_") + ";\n";
        }
    }

    // Are there any unrestricted?
    if (model.unrestricted) {
        output += "\n\n";
        for (var xxxx in model.unrestricted) {
            output += "unrestricted " + xxxx.replace(rxClean, "_") + ";\n";
        }
    }

    // And kick the string back
    return output;
}

/**
 * Auto-detect conversion direction based on input type.
 *
 * If the input has a `length` property (string or array), it's treated as
 * LP format text and converted to JSON. Otherwise, it's treated as a JSON
 * model and converted to LP format text.
 *
 * @param {object|string|string[]} model - LP format input or JSON model.
 * @returns {object|string} JSON model or LP format text.
 */
var reformat = function (model) {
    if (model.length) {
        return to_JSON(model);
    } else {
        return from_JSON(model);
    }
};

var ReformatLP = /*@__PURE__*/getDefaultExportFromCjs(reformat);

function createCut$1(type, varIndex, value) {
    return { type, varIndex, value };
}
function createBranch$1(relaxedEvaluation, cuts, depth, branchVarIndex, branchDirection, branchFractionality, parentEvaluation) {
    return {
        relaxedEvaluation,
        cuts,
        depth,
        branchVarIndex,
        branchDirection,
        branchFractionality,
        parentEvaluation,
    };
}
/**
 * Create an enhanced branch-and-cut service with configurable strategies.
 *
 * Key improvements over the basic service:
 * - **Pseudocost branching**: Learns from branching history to select better variables.
 * - **Hybrid node selection**: Starts depth-first (fast feasible solutions), then
 *   switches to best-first (optimal convergence) after finding the first solution.
 * - **Strong branching**: Evaluates multiple candidates by estimating LP improvements.
 *
 * @param options - Configuration for node/variable selection strategies.
 * @returns An EnhancedBranchAndCutService instance.
 */
function createEnhancedBranchAndCutService(options = {}) {
    const { nodeSelection = "hybrid", branching = "pseudocost", useDiving: _useDiving = true, // Reserved for future diving heuristic
    strongBranchingCandidates = 5, } = options;
    // Pseudocost data per variable index
    const pseudoCosts = new Map();
    const getPseudoCost = (varIndex) => {
        let data = pseudoCosts.get(varIndex);
        if (!data) {
            data = { upSum: 0, upCount: 0, downSum: 0, downCount: 0 };
            pseudoCosts.set(varIndex, data);
        }
        return data;
    };
    const updatePseudoCost = (varIndex, direction, improvement, fraction) => {
        const data = getPseudoCost(varIndex);
        const normalizedImprovement = improvement / (direction === "up" ? 1 - fraction : fraction);
        if (direction === "up") {
            data.upSum += normalizedImprovement;
            data.upCount++;
        }
        else {
            data.downSum += normalizedImprovement;
            data.downCount++;
        }
    };
    const getScore = (varIndex, fraction) => {
        const data = getPseudoCost(varIndex);
        // Use geometric mean of up and down pseudocosts
        const upPseudo = data.upCount > 0 ? data.upSum / data.upCount : 1;
        const downPseudo = data.downCount > 0 ? data.downSum / data.downCount : 1;
        const upEstimate = upPseudo * (1 - fraction);
        const downEstimate = downPseudo * fraction;
        // Product score (like SCIP's default)
        return Math.max(upEstimate, 1e-6) * Math.max(downEstimate, 1e-6);
    };
    const selectBranchingVariable = (tableau, _currentEval) => {
        const width = tableau.width;
        const matrix = tableau.matrix;
        const rhsColumn = tableau.rhsColumn;
        const integerVars = tableau.model.integerVariables;
        const precision = tableau.precision;
        let candidates = [];
        // Collect fractional variables
        for (const variable of integerVars) {
            const varIndex = variable.index;
            const row = tableau.rowByVarIndex[varIndex];
            if (row !== -1) {
                const value = matrix[row * width + rhsColumn];
                const fraction = integerDistance(value);
                if (fraction > precision) {
                    candidates.push({ index: varIndex, value, fraction });
                }
            }
        }
        if (candidates.length === 0)
            return null;
        if (branching === "most-fractional") {
            // Original strategy - pick most fractional
            candidates.sort((a, b) => b.fraction - a.fraction);
            return { index: candidates[0].index, value: candidates[0].value };
        }
        if (branching === "pseudocost") {
            // Score by pseudocosts
            let bestScore = -Infinity;
            let bestCandidate = candidates[0];
            for (const candidate of candidates) {
                const score = getScore(candidate.index, candidate.fraction);
                if (score > bestScore) {
                    bestScore = score;
                    bestCandidate = candidate;
                }
            }
            return { index: bestCandidate.index, value: bestCandidate.value };
        }
        if (branching === "strong") {
            // Strong branching on top candidates
            // Sort by most fractional first
            candidates.sort((a, b) => b.fraction - a.fraction);
            candidates = candidates.slice(0, strongBranchingCandidates);
            let bestScore = -Infinity;
            let bestCandidate = candidates[0];
            // For strong branching, we'd solve LP relaxations
            // Here we use a simplified version with pseudocost estimation
            for (const candidate of candidates) {
                const data = getPseudoCost(candidate.index);
                // If we have enough pseudocost data, use it
                if (data.upCount >= 2 && data.downCount >= 2) {
                    const score = getScore(candidate.index, candidate.fraction);
                    if (score > bestScore) {
                        bestScore = score;
                        bestCandidate = candidate;
                    }
                }
                else {
                    // Fall back to most fractional
                    const score = candidate.fraction * (1 - candidate.fraction);
                    if (score > bestScore) {
                        bestScore = score;
                        bestCandidate = candidate;
                    }
                }
            }
            return { index: bestCandidate.index, value: bestCandidate.value };
        }
        return { index: candidates[0].index, value: candidates[0].value };
    };
    const applyCuts = (tableau, branchingCuts) => {
        var _a;
        tableau.restore();
        tableau.addCutConstraints(branchingCuts);
        tableau.simplex();
        if (((_a = tableau.model) === null || _a === void 0 ? void 0 : _a.useMIRCuts) && tableau.feasible) {
            let fractionalVolumeImproved = true;
            let mirIterations = 0;
            const maxMIRIterations = 3;
            while (fractionalVolumeImproved && mirIterations < maxMIRIterations) {
                const fractionalVolumeBefore = tableau.computeFractionalVolume(true);
                tableau.applyMIRCuts();
                tableau.simplex();
                const fractionalVolumeAfter = tableau.computeFractionalVolume(true);
                mirIterations++;
                if (fractionalVolumeAfter >= 0.9 * fractionalVolumeBefore) {
                    fractionalVolumeImproved = false;
                }
            }
        }
    };
    const branchAndCut = (tableau) => {
        var _a, _b, _c, _d, _e;
        const branches = new BranchMinHeap();
        const depthFirstStack = [];
        let iterations = 0;
        const tolerance = (_b = (_a = tableau.model) === null || _a === void 0 ? void 0 : _a.tolerance) !== null && _b !== void 0 ? _b : 0;
        let toleranceFlag = true;
        const hasTimeout = !!((_c = tableau.model) === null || _c === void 0 ? void 0 : _c.timeout);
        let terminalTime = 1e99;
        if (hasTimeout) {
            terminalTime = Date.now() + tableau.model.timeout;
        }
        let bestEvaluation = Infinity;
        let bestBranch = null;
        const bestOptionalObjectivesEvaluations = [];
        for (let oInit = 0; oInit < tableau.optionalObjectives.length; oInit += 1) {
            bestOptionalObjectivesEvaluations.push(Infinity);
        }
        // Configuration for hybrid node selection
        const switchTobestFirstAfterSolutions = 1;
        let solutionsFound = 0;
        let useDepthFirst = nodeSelection === "depth-first" || nodeSelection === "hybrid";
        const branch = createBranch$1(-Infinity, [], 0);
        let acceptableThreshold;
        if (useDepthFirst) {
            depthFirstStack.push(branch);
        }
        else {
            branches.push(branch);
        }
        while ((useDepthFirst ? depthFirstStack.length > 0 : !branches.isEmpty()) &&
            toleranceFlag === true &&
            (!hasTimeout || Date.now() < terminalTime)) {
            if ((_d = tableau.model) === null || _d === void 0 ? void 0 : _d.isMinimization) {
                acceptableThreshold = tableau.bestPossibleEval * (1 + tolerance);
            }
            else {
                acceptableThreshold = tableau.bestPossibleEval * (1 - tolerance);
            }
            if (tolerance > 0 && bestEvaluation < acceptableThreshold) {
                toleranceFlag = false;
            }
            // Select next node based on strategy
            let activeBranch;
            if (useDepthFirst && depthFirstStack.length > 0) {
                activeBranch = depthFirstStack.pop();
            }
            else if (!branches.isEmpty()) {
                activeBranch = branches.pop();
            }
            else {
                break;
            }
            if (activeBranch.relaxedEvaluation >= bestEvaluation) {
                continue;
            }
            const cuts = activeBranch.cuts;
            tableau.evaluation;
            applyCuts(tableau, cuts);
            iterations++;
            if (!tableau.feasible) {
                continue;
            }
            const evaluation = tableau.evaluation;
            if (evaluation > bestEvaluation) {
                continue;
            }
            // Update pseudocosts based on observed improvement
            if (activeBranch.branchVarIndex !== undefined &&
                activeBranch.branchDirection !== undefined &&
                activeBranch.branchFractionality !== undefined &&
                activeBranch.parentEvaluation !== undefined) {
                const improvement = Math.abs(evaluation - activeBranch.parentEvaluation);
                updatePseudoCost(activeBranch.branchVarIndex, activeBranch.branchDirection, improvement, activeBranch.branchFractionality);
            }
            if (evaluation === bestEvaluation) {
                let isCurrentEvaluationWorse = true;
                for (let o = 0; o < tableau.optionalObjectives.length; o++) {
                    if (tableau.optionalObjectives[o].reducedCosts[0] >
                        bestOptionalObjectivesEvaluations[o]) {
                        break;
                    }
                    else if (tableau.optionalObjectives[o].reducedCosts[0] <
                        bestOptionalObjectivesEvaluations[o]) {
                        isCurrentEvaluationWorse = false;
                        break;
                    }
                }
                if (isCurrentEvaluationWorse) {
                    continue;
                }
            }
            if (tableau.isIntegral()) {
                tableau.__isIntegral = true;
                solutionsFound++;
                if (iterations === 1) {
                    tableau.branchAndCutIterations = iterations;
                    return;
                }
                bestBranch = activeBranch;
                bestEvaluation = evaluation;
                for (let oCopy = 0; oCopy < tableau.optionalObjectives.length; oCopy++) {
                    bestOptionalObjectivesEvaluations[oCopy] =
                        tableau.optionalObjectives[oCopy].reducedCosts[0];
                }
                if ((_e = tableau.model) === null || _e === void 0 ? void 0 : _e.keep_solutions) {
                    const nowSolution = tableau.model.tableau.getSolution();
                    const store = nowSolution.generateSolutionSet();
                    store.result = nowSolution.evaluation;
                    if (!tableau.model.solutions) {
                        tableau.model.solutions = [];
                    }
                    tableau.model.solutions.push(store);
                }
                // Switch to best-first after finding solutions
                if (nodeSelection === "hybrid" &&
                    solutionsFound >= switchTobestFirstAfterSolutions) {
                    useDepthFirst = false;
                    // Move remaining depth-first nodes to priority queue
                    while (depthFirstStack.length > 0) {
                        branches.push(depthFirstStack.pop());
                    }
                }
            }
            else {
                if (iterations === 1) {
                    tableau.save();
                }
                // Use enhanced branching variable selection
                const variable = selectBranchingVariable(tableau);
                if (!variable)
                    continue;
                const varIndex = variable.index;
                const varValue = variable.value;
                const cutsHigh = [];
                const cutsLow = [];
                const nCuts = cuts.length;
                for (let c = 0; c < nCuts; c++) {
                    const cut = cuts[c];
                    if (cut.varIndex === varIndex) {
                        if (cut.type === "min") {
                            cutsLow.push(cut);
                        }
                        else {
                            cutsHigh.push(cut);
                        }
                    }
                    else {
                        cutsHigh.push(cut);
                        cutsLow.push(cut);
                    }
                }
                const ceilVal = Math.ceil(varValue);
                const floorVal = Math.floor(varValue);
                const fracUp = ceilVal - varValue; // Distance to ceil
                const fracDown = varValue - floorVal; // Distance to floor
                const cutHigh = createCut$1("min", varIndex, ceilVal);
                cutsHigh.push(cutHigh);
                const cutLow = createCut$1("max", varIndex, floorVal);
                cutsLow.push(cutLow);
                const newDepth = activeBranch.depth + 1;
                if (useDepthFirst) {
                    // Push in reverse order so 'up' branch is explored first
                    // (often better for minimization with binary vars)
                    depthFirstStack.push(createBranch$1(evaluation, cutsLow, newDepth, varIndex, "down", fracDown, evaluation));
                    depthFirstStack.push(createBranch$1(evaluation, cutsHigh, newDepth, varIndex, "up", fracUp, evaluation));
                }
                else {
                    branches.push(createBranch$1(evaluation, cutsHigh, newDepth, varIndex, "up", fracUp, evaluation));
                    branches.push(createBranch$1(evaluation, cutsLow, newDepth, varIndex, "down", fracDown, evaluation));
                }
            }
        }
        if (bestBranch !== null) {
            applyCuts(tableau, bestBranch.cuts);
        }
        tableau.branchAndCutIterations = iterations;
    };
    return { applyCuts, branchAndCut };
}

/**
 * Capture the current tableau state as a lightweight checkpoint.
 * All arrays are copied by value so the checkpoint is independent of future mutations.
 */
function createCheckpoint(tableau) {
    return {
        matrix: new Float64Array(tableau.matrix),
        width: tableau.width,
        height: tableau.height,
        nVars: tableau.nVars,
        varIndexByRow: tableau.varIndexByRow.slice(),
        varIndexByCol: tableau.varIndexByCol.slice(),
        rowByVarIndex: tableau.rowByVarIndex.slice(),
        colByVarIndex: tableau.colByVarIndex.slice(),
        availableIndexes: tableau.availableIndexes.slice(),
        lastElementIndex: tableau.lastElementIndex,
        evaluation: tableau.evaluation,
        feasible: tableau.feasible,
    };
}
/**
 * Restore a tableau's state from a checkpoint.
 * Reuses existing arrays where possible to avoid allocation.
 */
function restoreCheckpoint(tableau, checkpoint) {
    // Only copy if sizes match, otherwise need full restore
    if (tableau.matrix.length >= checkpoint.matrix.length) {
        tableau.matrix.set(checkpoint.matrix);
    }
    else {
        tableau.matrix = new Float64Array(checkpoint.matrix);
    }
    tableau.width = checkpoint.width;
    tableau.height = checkpoint.height;
    tableau.nVars = checkpoint.nVars;
    // Restore arrays
    const height = checkpoint.height;
    for (let i = 0; i < height; i++) {
        tableau.varIndexByRow[i] = checkpoint.varIndexByRow[i];
    }
    tableau.varIndexByRow.length = height;
    const width = checkpoint.width;
    for (let i = 0; i < width; i++) {
        tableau.varIndexByCol[i] = checkpoint.varIndexByCol[i];
    }
    tableau.varIndexByCol.length = width;
    const nVars = checkpoint.nVars;
    for (let i = 0; i < nVars; i++) {
        tableau.rowByVarIndex[i] = checkpoint.rowByVarIndex[i];
        tableau.colByVarIndex[i] = checkpoint.colByVarIndex[i];
    }
    tableau.availableIndexes = checkpoint.availableIndexes.slice();
    tableau.lastElementIndex = checkpoint.lastElementIndex;
    tableau.evaluation = checkpoint.evaluation;
    tableau.feasible = checkpoint.feasible;
}
function createCut(type, varIndex, value) {
    return { type, varIndex, value };
}
function createBranch(relaxedEvaluation, cuts, depth, parentCheckpoint, newCut) {
    return { relaxedEvaluation, cuts, depth, parentCheckpoint, newCut };
}
/**
 * Create an incremental branch-and-cut service with checkpoint-based restoration.
 *
 * Key optimization: instead of always restoring to root and reapplying all cuts,
 * child nodes store a parent checkpoint and apply only their new cut. This reduces
 * cut application cost from O(depth) to O(1) per node in depth-first traversal.
 *
 * **Memory trade-off**: Stores one checkpoint per active tree path (capped by maxCheckpoints).
 * Falls back to full-restore when the checkpoint limit is exceeded.
 *
 * @param options - Configuration for strategies and checkpoint limits.
 * @returns An IncrementalBranchAndCutService instance.
 */
function createIncrementalBranchAndCutService(options = {}) {
    const { nodeSelection = "hybrid", branching = "pseudocost", maxCheckpoints = 50, // Limit checkpoints to avoid memory overhead
     } = options;
    const pseudoCosts = new Map();
    const getPseudoCost = (varIndex) => {
        let data = pseudoCosts.get(varIndex);
        if (!data) {
            data = { upSum: 0, upCount: 0, downSum: 0, downCount: 0 };
            pseudoCosts.set(varIndex, data);
        }
        return data;
    };
    const updatePseudoCost = (varIndex, direction, improvement, fraction) => {
        const data = getPseudoCost(varIndex);
        const normalizedImprovement = improvement / (direction === "up" ? 1 - fraction : fraction);
        if (direction === "up") {
            data.upSum += normalizedImprovement;
            data.upCount++;
        }
        else {
            data.downSum += normalizedImprovement;
            data.downCount++;
        }
    };
    const getScore = (varIndex, fraction) => {
        const data = getPseudoCost(varIndex);
        const upPseudo = data.upCount > 0 ? data.upSum / data.upCount : 1;
        const downPseudo = data.downCount > 0 ? data.downSum / data.downCount : 1;
        const upEstimate = upPseudo * (1 - fraction);
        const downEstimate = downPseudo * fraction;
        return Math.max(upEstimate, 1e-6) * Math.max(downEstimate, 1e-6);
    };
    const selectBranchingVariable = (tableau) => {
        const width = tableau.width;
        const matrix = tableau.matrix;
        const rhsColumn = tableau.rhsColumn;
        const integerVars = tableau.model.integerVariables;
        const precision = tableau.precision;
        const candidates = [];
        for (const variable of integerVars) {
            const varIndex = variable.index;
            const row = tableau.rowByVarIndex[varIndex];
            if (row !== -1) {
                const value = matrix[row * width + rhsColumn];
                const fraction = integerDistance(value);
                if (fraction > precision) {
                    candidates.push({ index: varIndex, value, fraction });
                }
            }
        }
        if (candidates.length === 0)
            return null;
        if (branching === "most-fractional") {
            candidates.sort((a, b) => b.fraction - a.fraction);
            return candidates[0];
        }
        // Pseudocost branching
        let bestScore = -Infinity;
        let bestCandidate = candidates[0];
        for (const candidate of candidates) {
            const score = getScore(candidate.index, candidate.fraction);
            if (score > bestScore) {
                bestScore = score;
                bestCandidate = candidate;
            }
        }
        return bestCandidate;
    };
    // Standard applyCuts - restores to root and applies all cuts
    const applyCuts = (tableau, branchingCuts) => {
        var _a;
        tableau.restore();
        tableau.addCutConstraints(branchingCuts);
        tableau.simplex();
        if (((_a = tableau.model) === null || _a === void 0 ? void 0 : _a.useMIRCuts) && tableau.feasible) {
            let fractionalVolumeImproved = true;
            let mirIterations = 0;
            const maxMIRIterations = 3;
            while (fractionalVolumeImproved && mirIterations < maxMIRIterations) {
                const fractionalVolumeBefore = tableau.computeFractionalVolume(true);
                tableau.applyMIRCuts();
                tableau.simplex();
                const fractionalVolumeAfter = tableau.computeFractionalVolume(true);
                mirIterations++;
                if (fractionalVolumeAfter >= 0.9 * fractionalVolumeBefore) {
                    fractionalVolumeImproved = false;
                }
            }
        }
    };
    // Incremental applyCuts - uses parent checkpoint if available
    const applyIncrementalCuts = (tableau, branch) => {
        var _a;
        if (branch.parentCheckpoint && branch.newCut) {
            // Fast path: restore parent and apply only new cut
            restoreCheckpoint(tableau, branch.parentCheckpoint);
            tableau.addCutConstraints([branch.newCut]);
            tableau.simplex();
        }
        else {
            // Fallback: full restore from root
            tableau.restore();
            tableau.addCutConstraints(branch.cuts);
            tableau.simplex();
        }
        if (((_a = tableau.model) === null || _a === void 0 ? void 0 : _a.useMIRCuts) && tableau.feasible) {
            let fractionalVolumeImproved = true;
            let mirIterations = 0;
            const maxMIRIterations = 3;
            while (fractionalVolumeImproved && mirIterations < maxMIRIterations) {
                const fractionalVolumeBefore = tableau.computeFractionalVolume(true);
                tableau.applyMIRCuts();
                tableau.simplex();
                const fractionalVolumeAfter = tableau.computeFractionalVolume(true);
                mirIterations++;
                if (fractionalVolumeAfter >= 0.9 * fractionalVolumeBefore) {
                    fractionalVolumeImproved = false;
                }
            }
        }
    };
    const branchAndCut = (tableau) => {
        var _a, _b, _c, _d, _e;
        const branches = new BranchMinHeap();
        const depthFirstStack = [];
        let iterations = 0;
        let checkpointCount = 0;
        const tolerance = (_b = (_a = tableau.model) === null || _a === void 0 ? void 0 : _a.tolerance) !== null && _b !== void 0 ? _b : 0;
        let toleranceFlag = true;
        const hasTimeout = !!((_c = tableau.model) === null || _c === void 0 ? void 0 : _c.timeout);
        let terminalTime = 1e99;
        if (hasTimeout) {
            terminalTime = Date.now() + tableau.model.timeout;
        }
        let bestEvaluation = Infinity;
        let bestBranch = null;
        const bestOptionalObjectivesEvaluations = [];
        for (let oInit = 0; oInit < tableau.optionalObjectives.length; oInit++) {
            bestOptionalObjectivesEvaluations.push(Infinity);
        }
        const switchToBestFirstAfterSolutions = 1;
        let solutionsFound = 0;
        let useDepthFirst = nodeSelection === "depth-first" || nodeSelection === "hybrid";
        const rootBranch = createBranch(-Infinity, [], 0);
        if (useDepthFirst) {
            depthFirstStack.push(rootBranch);
        }
        else {
            branches.push(rootBranch);
        }
        while ((useDepthFirst ? depthFirstStack.length > 0 : !branches.isEmpty()) &&
            toleranceFlag === true &&
            (!hasTimeout || Date.now() < terminalTime)) {
            let acceptableThreshold;
            if ((_d = tableau.model) === null || _d === void 0 ? void 0 : _d.isMinimization) {
                acceptableThreshold = tableau.bestPossibleEval * (1 + tolerance);
            }
            else {
                acceptableThreshold = tableau.bestPossibleEval * (1 - tolerance);
            }
            if (tolerance > 0 && bestEvaluation < acceptableThreshold) {
                toleranceFlag = false;
            }
            let activeBranch;
            if (useDepthFirst && depthFirstStack.length > 0) {
                activeBranch = depthFirstStack.pop();
            }
            else if (!branches.isEmpty()) {
                activeBranch = branches.pop();
            }
            else {
                break;
            }
            if (activeBranch.relaxedEvaluation >= bestEvaluation) {
                continue;
            }
            const parentEval = tableau.evaluation;
            // Use incremental restoration if available
            applyIncrementalCuts(tableau, activeBranch);
            iterations++;
            if (!tableau.feasible) {
                continue;
            }
            const evaluation = tableau.evaluation;
            if (evaluation > bestEvaluation) {
                continue;
            }
            // Update pseudocosts
            if (activeBranch.newCut && parentEval !== 0) {
                const improvement = Math.abs(evaluation - parentEval);
                const fraction = 0.5;
                updatePseudoCost(activeBranch.newCut.varIndex, activeBranch.newCut.type === "min" ? "up" : "down", improvement, fraction);
            }
            if (evaluation === bestEvaluation) {
                let isCurrentEvaluationWorse = true;
                for (let o = 0; o < tableau.optionalObjectives.length; o++) {
                    if (tableau.optionalObjectives[o].reducedCosts[0] >
                        bestOptionalObjectivesEvaluations[o]) {
                        break;
                    }
                    else if (tableau.optionalObjectives[o].reducedCosts[0] <
                        bestOptionalObjectivesEvaluations[o]) {
                        isCurrentEvaluationWorse = false;
                        break;
                    }
                }
                if (isCurrentEvaluationWorse) {
                    continue;
                }
            }
            if (tableau.isIntegral()) {
                tableau.__isIntegral = true;
                solutionsFound++;
                if (iterations === 1) {
                    tableau.branchAndCutIterations = iterations;
                    return;
                }
                bestBranch = activeBranch;
                bestEvaluation = evaluation;
                for (let oCopy = 0; oCopy < tableau.optionalObjectives.length; oCopy++) {
                    bestOptionalObjectivesEvaluations[oCopy] =
                        tableau.optionalObjectives[oCopy].reducedCosts[0];
                }
                if ((_e = tableau.model) === null || _e === void 0 ? void 0 : _e.keep_solutions) {
                    const nowSolution = tableau.model.tableau.getSolution();
                    const store = nowSolution.generateSolutionSet();
                    store.result = nowSolution.evaluation;
                    if (!tableau.model.solutions) {
                        tableau.model.solutions = [];
                    }
                    tableau.model.solutions.push(store);
                }
                // Switch to best-first after finding solutions
                if (nodeSelection === "hybrid" &&
                    solutionsFound >= switchToBestFirstAfterSolutions) {
                    useDepthFirst = false;
                    while (depthFirstStack.length > 0) {
                        branches.push(depthFirstStack.pop());
                    }
                }
            }
            else {
                if (iterations === 1) {
                    tableau.save();
                }
                const variable = selectBranchingVariable(tableau);
                if (!variable)
                    continue;
                const varIndex = variable.index;
                const varValue = variable.value;
                // Create checkpoint for children (only if under limit)
                let checkpoint;
                if (useDepthFirst && checkpointCount < maxCheckpoints) {
                    checkpoint = createCheckpoint(tableau);
                    checkpointCount++;
                }
                const cutsHigh = [];
                const cutsLow = [];
                const nCuts = activeBranch.cuts.length;
                for (let c = 0; c < nCuts; c++) {
                    const cut = activeBranch.cuts[c];
                    if (cut.varIndex === varIndex) {
                        if (cut.type === "min") {
                            cutsLow.push(cut);
                        }
                        else {
                            cutsHigh.push(cut);
                        }
                    }
                    else {
                        cutsHigh.push(cut);
                        cutsLow.push(cut);
                    }
                }
                const min = Math.ceil(varValue);
                const max = Math.floor(varValue);
                const cutHigh = createCut("min", varIndex, min);
                cutsHigh.push(cutHigh);
                const cutLow = createCut("max", varIndex, max);
                cutsLow.push(cutLow);
                const newDepth = activeBranch.depth + 1;
                if (useDepthFirst) {
                    // Push with parent checkpoint for incremental restoration
                    depthFirstStack.push(createBranch(evaluation, cutsLow, newDepth, checkpoint, cutLow));
                    depthFirstStack.push(createBranch(evaluation, cutsHigh, newDepth, checkpoint, cutHigh));
                }
                else {
                    // Best-first doesn't use checkpoints (would need too much memory)
                    branches.push(createBranch(evaluation, cutsHigh, newDepth));
                    branches.push(createBranch(evaluation, cutsLow, newDepth));
                }
            }
        }
        if (bestBranch !== null) {
            applyCuts(tableau, bestBranch.cuts);
        }
        tableau.branchAndCutIterations = iterations;
    };
    return { applyCuts, branchAndCut };
}

/**
 * @file src/main.ts
 * @description Core Solver class implementation
 *
 * Orchestrates the complete solving pipeline:
 * - Model parsing and validation
 * - Simplex algorithm for linear programming
 * - Branch-and-cut for mixed-integer programming
 * - Multi-objective optimization via Polyopt
 * - External solver delegation (e.g., lp_solve)
 */
/**
 * Main solver class providing the public API for solving optimization problems.
 *
 * Typically used as a singleton (exported as `solver` from this module).
 * Orchestrates model parsing, validation, simplex/B&C solving, and
 * multi-objective optimization.
 *
 * @example
 * ```ts
 * import solver from "javascript-lp-solver";
 * const result = solver.Solve({ optimize: "profit", opType: "max", ... });
 * ```
 */
class Solver {
    constructor() {
        /** Model class constructor for programmatic model building. */
        this.Model = Model;
        /** Tableau class constructor (advanced: for direct tableau manipulation). */
        this.Tableau = Tableau;
        /** Constraint class constructor. */
        this.Constraint = Constraint;
        /** Variable class constructor. */
        this.Variable = Variable;
        /** Numeral class constructor. */
        this.Numeral = Numeral;
        /** Term class constructor. */
        this.Term = Term;
        /** Registry of external solver integrations (e.g., lp_solve). */
        this.External = External;
        /** LP format conversion utility for external solvers. */
        this.ReformatLP = ReformatLP;
        /** Default branch-and-cut service instance. */
        this.branchAndCutService = createBranchAndCutService();
        /** Convenience method to run branch-and-cut on a tableau. */
        this.branchAndCut = (tableau) => this.branchAndCutService.branchAndCut(tableau);
        /** Reference to the most recently solved Model instance (useful for post-solve inspection). */
        this.lastSolvedModel = null;
    }
    /**
     * Select the appropriate branch-and-cut service based on model options.
     *
     * Enhanced strategies can be enabled via model.options:
     * - nodeSelection: 'best-first' | 'depth-first' | 'hybrid'
     * - branching: 'most-fractional' | 'pseudocost' | 'strong'
     * - useIncremental: true to use incremental state management (experimental)
     */
    selectBranchAndCutService(model) {
        var _a, _b, _c, _d;
        const options = model.options;
        const useEnhanced = (options === null || options === void 0 ? void 0 : options.nodeSelection) || (options === null || options === void 0 ? void 0 : options.branching);
        const useIncremental = (options === null || options === void 0 ? void 0 : options.useIncremental) === true; // Must explicitly enable
        if (useIncremental) {
            return createIncrementalBranchAndCutService({
                nodeSelection: (_a = options === null || options === void 0 ? void 0 : options.nodeSelection) !== null && _a !== void 0 ? _a : "hybrid",
                branching: (_b = options === null || options === void 0 ? void 0 : options.branching) !== null && _b !== void 0 ? _b : "pseudocost",
            });
        }
        if (useEnhanced) {
            return createEnhancedBranchAndCutService({
                nodeSelection: (_c = options === null || options === void 0 ? void 0 : options.nodeSelection) !== null && _c !== void 0 ? _c : "hybrid",
                branching: (_d = options === null || options === void 0 ? void 0 : options.branching) !== null && _d !== void 0 ? _d : "pseudocost",
                useDiving: true,
            });
        }
        return createBranchAndCutService();
    }
    /**
     * Solve a linear or mixed-integer programming problem.
     *
     * @param model - Problem definition (JSON format or Model instance)
     * @param precision - Tolerance for integer constraints (default: 1e-9)
     * @param full - If true, return full Solution object; otherwise return simplified result
     * @param validate - If true, run model through validation functions
     * @returns Solution object or simplified result with variable values
     */
    Solve(model, precision, full, validate) {
        // Run validation if requested
        if (validate) {
            for (const test in validation) {
                const validator = validation[test];
                if (typeof validator === "function") {
                    model = validator(model);
                }
            }
        }
        if (!model) {
            throw new Error("Solver requires a model to operate on");
        }
        // Handle multi-objective optimization
        if (typeof model.optimize === "object") {
            if (Object.keys(model.optimize).length > 1) {
                return Polyopt(this, model);
            }
        }
        // Handle external solver delegation
        if (model.external) {
            return this.solveWithExternalSolver(model);
        }
        // Solve with internal solver
        let modelInstance;
        if (!(model instanceof Model)) {
            const branchAndCutService = this.selectBranchAndCutService(model);
            modelInstance = new Model(precision, undefined, branchAndCutService).loadJson(model);
        }
        else {
            modelInstance = model;
        }
        const solution = modelInstance.solve();
        this.lastSolvedModel = modelInstance;
        solution.solutionSet = solution.generateSolutionSet();
        // Return full solution or simplified result
        if (full) {
            return solution;
        }
        return this.buildSimplifiedResult(solution);
    }
    /**
     * Delegate solving to an external solver (e.g., lp_solve).
     */
    solveWithExternalSolver(model) {
        var _a;
        const solvers = Object.keys(External);
        const solverList = JSON.stringify(solvers);
        if (!((_a = model.external) === null || _a === void 0 ? void 0 : _a.solver)) {
            throw new Error(`Model has 'external' object without solver attribute. Available: ${solverList}`);
        }
        const requestedSolver = model.external.solver;
        if (!External[requestedSolver]) {
            throw new Error(`Solver '${requestedSolver}' not supported. Available: ${solverList}`);
        }
        return External[requestedSolver].solve(model);
    }
    /**
     * Build a simplified result object from a full solution.
     */
    buildSimplifiedResult(solution) {
        const result = {
            feasible: solution.feasible,
            result: solution.evaluation,
            bounded: solution.bounded,
        };
        if (solution._tableau.__isIntegral) {
            result.isIntegral = true;
        }
        // Add non-zero variable values
        for (const varId of Object.keys(solution.solutionSet)) {
            const value = solution.solutionSet[varId];
            if (value !== 0) {
                result[varId] = value;
            }
        }
        return result;
    }
    /**
     * Solve a multi-objective optimization problem.
     *
     * Returns a compromise solution using the mid-point formula between
     * individually optimized objectives.
     *
     * @example
     * const model = {
     *     optimize: { profit: "max", risk: "min" },
     *     constraints: { budget: { max: 1000 } },
     *     variables: { ... }
     * };
     * const result = solver.MultiObjective(model);
     */
    MultiObjective(model) {
        return Polyopt(this, model);
    }
}
// Create singleton instance
const solver = new Solver();
// UMD module exports for various environments
if (typeof define === "function") {
    // AMD (RequireJS)
    define([], () => solver);
}
else if (typeof window === "object") {
    // Browser global
    window.solver = solver;
}
else if (typeof self === "object") {
    // Web Worker
    self.solver = solver;
}

/**
 * @file src/solver.ts
 * @description Main entry point for jsLPSolver library
 *
 * Re-exports the solver instance and all public types. This is the primary
 * import target for library consumers.
 *
 * @example
 * import solver from "javascript-lp-solver";
 * const result = solver.Solve(model);
 */

export { solver as default };
