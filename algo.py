from collections import defaultdict, deque
from typing import List, Set, Dict, Tuple, Optional

class GrammarException(Exception):
    pass

class Grammar:
    def __init__(self, non_terminals: Set[str], terminals: Set[str], start_symbol: str):
        self.non_terminals = non_terminals
        self.terminals = terminals
        self.start_symbol = start_symbol
        self.rules: Dict[str, List[List[str]]] = defaultdict(list)

    def add_rule(self, left: str, right: List[str]):
        if left not in self.non_terminals:
            raise GrammarException(f"Left side '{left}' is not a NonTerminal")
        for sym in right:
            if sym not in self.non_terminals and sym not in self.terminals:
                raise GrammarException(f"Unknown symbol '{sym}' in rule {left}->{''.join(right)}")
        self.rules[left].append(right)

class LR1Item:
    """
    Ситуация LR(1): [A -> alpha . beta, lookahead]
    """
    __slots__ = ('head', 'body', 'dot', 'lookahead', '_hash')

    def __init__(self, head: str, body: tuple, dot: int, lookahead: str):
        self.head = head
        self.body = body
        self.dot = dot
        self.lookahead = lookahead
        self._hash = hash((head, body, dot, lookahead))

    def next_symbol(self):
        if self.dot < len(self.body):
            return self.body[self.dot]
        return None

    def rest_after_next(self):
        return self.body[self.dot + 1:]

    def __eq__(self, other):
        if self is other: return True
        if not isinstance(other, LR1Item): return False
        return (self._hash == other._hash and
                self.head == other.head and
                self.body == other.body and
                self.dot == other.dot and
                self.lookahead == other.lookahead)

    def __hash__(self):
        return self._hash

    def __repr__(self):
        body_list = list(self.body)
        body_list.insert(self.dot, ".")
        return f"[{self.head}->{''.join(body_list)}, {self.lookahead}]"

class LR1Parser:
    def __init__(self):
        self.grammar = None
        self.action_table = {}
        self.goto_table = {}
        self.first_sets = defaultdict(set)
        self.augmented_start = "S'"
        self.end_marker = "$"

    def fit(self, grammar: Grammar):
        if grammar.start_symbol not in grammar.non_terminals:
            raise GrammarException(f"Start symbol '{grammar.start_symbol}' invalid")
        
        self.grammar = grammar
        terminals_ext = self.grammar.terminals | {self.end_marker}
        
        self._compute_first_sets()

        start_rule_body = (self.grammar.start_symbol,)
        start_item = LR1Item(self.augmented_start, start_rule_body, 0, self.end_marker)
        
        initial_state = self._closure({start_item})
        
        states = [initial_state]
        state_map = {initial_state: 0}
        queue = deque([0])

        while queue:
            state_id = queue.popleft()
            current_state_items = states[state_id]

            transitions = defaultdict(set)
            for item in current_state_items:
                nxt = item.next_symbol()
                if nxt:
                    new_item = LR1Item(item.head, item.body, item.dot + 1, item.lookahead)
                    transitions[nxt].add(new_item)

            for symbol, items_group in transitions.items():
                next_state_items = self._closure(items_group)
                
                if next_state_items not in state_map:
                    new_id = len(states)
                    states.append(next_state_items)
                    state_map[next_state_items] = new_id
                    queue.append(new_id)
                
                next_state_id = state_map[next_state_items]

                if symbol in self.grammar.non_terminals:
                    self.goto_table[(state_id, symbol)] = next_state_id
                else:
                    self._add_action(state_id, symbol, ('shift', next_state_id))

            for item in current_state_items:
                if item.dot == len(item.body):
                    if item.head == self.augmented_start:
                        if item.lookahead == self.end_marker:
                            self._add_action(state_id, self.end_marker, ('accept', None))
                    else:
                        self._add_action(state_id, item.lookahead, ('reduce', (item.head, item.body)))

    def predict(self, word: str) -> bool:
        for char in word:
            if char not in self.grammar.terminals:
                return False
        
        input_tokens = list(word) + [self.end_marker]
        index = 0
        
        stack = [0]
        
        while True:
            current_state = stack[-1]
            current_token = input_tokens[index]
            
            action_key = (current_state, current_token)
            
            if action_key not in self.action_table:
                return False
            
            act_type, act_val = self.action_table[action_key]
            
            if act_type == 'shift':
                stack.append(act_val)
                index += 1
            
            elif act_type == 'reduce':
                head, body = act_val
                for _ in range(len(body)):
                    stack.pop()
                
                top_state = stack[-1]
                goto_key = (top_state, head)
                
                if goto_key not in self.goto_table:
                    return False
                
                stack.append(self.goto_table[goto_key])
                
            elif act_type == 'accept':
                return True


    def _add_action(self, state, symbol, action):
        key = (state, symbol)
        if key in self.action_table:
            existing = self.action_table[key]
            if existing != action:
                raise GrammarException(
                    f"LR(1) Conflict at state {state}, symbol '{symbol}': "
                    f"Existing {existing}, New {action}. Grammar is not LR(1)."
                )
        self.action_table[key] = action

    def _closure(self, items: Set[LR1Item]) -> frozenset:
        """
        Строит замыкание множества ситуаций.
        J = I
        repeat
            for each item [A -> alpha . B beta, a] in J
                for each rule B -> gamma in G
                    for each b in FIRST(beta a)
                        add [B -> . gamma, b] to J
        until no more items added
        """
        closure_set = set(items)
        queue = deque(items)
        
        while queue:
            item = queue.popleft()
            
            B = item.next_symbol()
            
            if B and B in self.grammar.non_terminals:
                beta = item.rest_after_next()
                
                suffix = list(beta) + [item.lookahead]
                
                lookaheads = self._get_first_of_sequence(suffix)
                
                for rule_body in self.grammar.rules[B]:
                    body_tuple = tuple(rule_body)
                    for b in lookaheads:
                        new_item = LR1Item(B, body_tuple, 0, b)
                        if new_item not in closure_set:
                            closure_set.add(new_item)
                            queue.append(new_item)
                            
        return frozenset(closure_set)

    def _compute_first_sets(self):
        first = self.first_sets
        for t in self.grammar.terminals:
            first[t].add(t)
        first[self.end_marker].add(self.end_marker)
        
        changed = True
        while changed:
            changed = False
            for head, bodies in self.grammar.rules.items():
                for body in bodies:
                    
                    calc_first = self._get_first_of_sequence(body)
                    
                    if not calc_first.issubset(first[head]):
                        first[head].update(calc_first)
                        changed = True

    def _get_first_of_sequence(self, sequence) -> Set[str]:
        result = set()
        all_nullable = True
        
        for sym in sequence:
            f_sym = self.first_sets[sym]
            
            is_sym_nullable = self._is_nullable(sym)
            
            result.update(f_sym)
            if not is_sym_nullable:
                all_nullable = False
                break
        
        return result

    def _is_nullable(self, sym):
        if sym in self.grammar.terminals or sym == self.end_marker:
            return False
        if not hasattr(self, '_nullable_cache'):
            self._precompute_nullable()
        return sym in self._nullable_cache

    def _precompute_nullable(self):
        self._nullable_cache = set()
        changed = True
        while changed:
            changed = False
            for head, bodies in self.grammar.rules.items():
                if head in self._nullable_cache: continue
                for body in bodies:
                    if len(body) == 0:
                        self._nullable_cache.add(head)
                        changed = True
                        break
                    if all(s in self._nullable_cache for s in body):
                        self._nullable_cache.add(head)
                        changed = True
                        break
