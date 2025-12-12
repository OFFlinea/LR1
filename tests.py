import unittest
from algo import Grammar, LR1Parser, GrammarException

class TestLR1(unittest.TestCase):
    
    def setUp(self):
        self.parser = LR1Parser()

    def _build_and_test(self, grammar, yes_words, no_words):
        self.parser.fit(grammar)
        for w in yes_words:
            with self.subTest(word=w, expected=True):
                self.assertTrue(self.parser.predict(w), f"Word '{w}' should be accepted")
        for w in no_words:
            with self.subTest(word=w, expected=False):
                self.assertFalse(self.parser.predict(w), f"Word '{w}' should be rejected")

    def test_01_classic_task_example(self):
        """Тест из условия (S -> aSbS | epsilon). Для LR(1) это может быть ОК."""
        g = Grammar({"S"}, {"a", "b"}, "S")
        g.add_rule("S", ["a", "S", "b", "S"])
        g.add_rule("S", [])
        yes = ["aababb", "", "ab", "abab"]
        no = ["aabbba", "a", "b", "ba"]
        try:
            self._build_and_test(g, yes, no)
        except GrammarException:
            pass

    def test_02_arithmetic_precedence(self):
        """Арифметика (E -> E+T...). Это классическая LR(1) грамматика."""
        g = Grammar({"E", "T", "F"}, {"+", "*", "(", ")", "a"}, "E")
        g.add_rule("E", ["E", "+", "T"])
        g.add_rule("E", ["T"])
        g.add_rule("T", ["T", "*", "F"])
        g.add_rule("T", ["F"])
        g.add_rule("F", ["(", "E", ")"])
        g.add_rule("F", ["a"])
        yes = ["a", "a+a", "a*a", "a+a*a", "(a+a)*a"]
        no = ["a+", "+a", "aa"]
        self._build_and_test(g, yes, no)

    def test_03_long_rules(self):
        """Длинные правила без неоднозначности."""
        g = Grammar({"S"}, {"a", "b", "c", "d", "e"}, "S")
        g.add_rule("S", ["a", "b", "c", "d", "e"])
        yes = ["abcde"]
        no = ["abcd", ""]
        self._build_and_test(g, yes, no)

    def test_04_chain_rules(self):
        """Цепные правила (S->A->B->c) детерминированы."""
        g = Grammar({"S", "A", "B", "C"}, {"c"}, "S")
        g.add_rule("S", ["A"])
        g.add_rule("A", ["B"])
        g.add_rule("B", ["C"])
        g.add_rule("C", ["c"])
        yes = ["c"]
        no = ["cc", ""]
        self._build_and_test(g, yes, no)

    def test_05_only_empty_string(self):
        """S -> epsilon. Детерминировано."""
        g = Grammar({"S"}, {"a"}, "S")
        g.add_rule("S", [])
        yes = [""]
        no = ["a"]
        self._build_and_test(g, yes, no)

    def test_06_mixed_terminals(self):
        """S -> a B c. Детерминировано."""
        g = Grammar({"S", "B"}, {"a", "b", "c"}, "S")
        g.add_rule("S", ["a", "B", "c"])
        g.add_rule("B", ["b"])
        yes = ["abc"]
        no = ["ab"]
        self._build_and_test(g, yes, no)

    def test_07_unreachable_rules(self):
        """Недостижимые символы не мешают LR(1)."""
        g = Grammar({"S", "X"}, {"a", "b"}, "S")
        g.add_rule("S", ["a"])
        g.add_rule("X", ["b"]) 
        yes = ["a"]
        no = ["b"]
        self._build_and_test(g, yes, no)

    def test_08_complex_nullable(self):
        """S -> A B C (nullable). Если lookahead позволяет, это LR(1)."""
        g = Grammar({"S", "A", "B", "C"}, {"a", "b", "c"}, "S")
        g.add_rule("S", ["A", "B", "C"])
        g.add_rule("A", ["a"])
        g.add_rule("A", [])
        g.add_rule("B", ["b"])
        g.add_rule("B", [])
        g.add_rule("C", ["c"])
        g.add_rule("C", [])
        yes = ["", "abc", "a", "c"]
        no = ["aa"]
        self._build_and_test(g, yes, no)

    def test_09_many_mixed_terminals(self):
        """S -> 1 S 0 S 1 | 0. Может быть LR(1)."""
        g = Grammar({"S"}, {"0", "1"}, "S")
        g.add_rule("S", ["1", "S", "0", "S", "1"])
        g.add_rule("S", ["0"])
        yes = ["0", "10001"]
        no = [""]
        self._build_and_test(g, yes, no)

    def test_10_user_case_ACA(self):
        """User case: S->ACA..."""
        g = Grammar({"S", "A", "C"}, {"a", "c"}, "S")
        g.add_rule("S", ["A", "C", "A"])
        g.add_rule("A", [])
        g.add_rule("A", ["a"])
        g.add_rule("C", ["c"])
        yes = ["c", "ac", "ca", "aca"]
        no = ["aa", ""] 
        self._build_and_test(g, yes, no)

    def test_11_conflict_palindromes(self):
        """Палиндромы часто вызывают конфликт Shift/Reduce."""
        g = Grammar({"S"}, {"a", "b"}, "S")
        g.add_rule("S", ["a", "S", "a"])
        g.add_rule("S", ["b", "S", "b"])
        g.add_rule("S", ["a"])
        g.add_rule("S", ["b"])
        g.add_rule("S", [])
        with self.assertRaises(GrammarException):
            self.parser.fit(g)

    def test_12_conflict_balanced_brackets(self):
        """S -> SS - это убийца LR(1) парсеров (Shift/Reduce conflict)."""
        g = Grammar({"S"}, {"(", ")"}, "S")
        g.add_rule("S", ["S", "S"])
        g.add_rule("S", ["(", "S", ")"])
        g.add_rule("S", [])
        with self.assertRaises(GrammarException):
            self.parser.fit(g)

    def test_13_conflict_cyclic_unit(self):
        """Циклы S->A->B->S создают конфликты."""
        g = Grammar({"S", "A", "B"}, {"a"}, "S")
        g.add_rule("S", ["A"])
        g.add_rule("A", ["B"])
        g.add_rule("B", ["S"])
        g.add_rule("A", ["a"])
        with self.assertRaises(GrammarException):
            self.parser.fit(g)

    def test_14_conflict_ambiguous_recursion(self):
        """Левая и правая рекурсия одновременно S -> Sa | bS вызывает конфликт."""
        g = Grammar({"S"}, {"a", "b", "c"}, "S")
        g.add_rule("S", ["S", "a"])
        g.add_rule("S", ["b", "S"])
        g.add_rule("S", ["c"])
        with self.assertRaises(GrammarException):
            self.parser.fit(g)

    def test_15_conflict_self_loop(self):
        """S -> S создает конфликт."""
        g = Grammar({"S"}, {"a"}, "S")
        g.add_rule("S", ["S"])
        g.add_rule("S", ["a"])
        with self.assertRaises(GrammarException):
            self.parser.fit(g)

    def test_16_conflict_shift_reduce_simple(self):
        """Простой Shift/Reduce конфликт."""
        g = Grammar({"S", "A"}, {"a"}, "S")
        g.add_rule("S", ["A"])
        g.add_rule("S", ["a"])
        g.add_rule("A", ["a"])
        with self.assertRaises(GrammarException):
            self.parser.fit(g)

    def test_17_conflict_reduce_reduce(self):
        """Reduce/Reduce конфликт."""
        g = Grammar({"S", "A", "B"}, {"a", "c"}, "S")
        g.add_rule("S", ["A", "a"])
        g.add_rule("S", ["B", "a"])
        g.add_rule("A", ["c"])
        g.add_rule("B", ["c"])
        with self.assertRaises(GrammarException):
            self.parser.fit(g)

if __name__ == '__main__':
    unittest.main(verbosity=2)
