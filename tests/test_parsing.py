import unittest

from threem.parsing import (options_dict, parse_mcqa_answer, parse_mcqa_answer_v1,
                            parse_mcqa_response)


class ParserTest(unittest.TestCase):
    def check(self, text, letter, method=None, **kwargs):
        got = parse_mcqa_answer(text, **kwargs)
        self.assertEqual(got[0], letter, (text, got))
        if method:
            self.assertEqual(got[1], method, (text, got))

    def test_answer_line(self):
        self.check("The capital is Paris.\nAnswer: B", "B", "answer_line")
        self.check("**Answer:** (c)", "C", "answer_line")
        self.check("Answer: $D$", "D", "answer_line")
        self.check("答案：A", "A", "answer_line")

    def test_last_answer_wins(self):
        self.check("Maybe Answer: A ... on reflection.\nAnswer: C", "C")

    def test_word_boundaries(self):
        self.check("Answer: Because the ring is commutative.", None)
        self.check("La réponse se trouve dans : A", "A")       # "dans" is not the keyword "ans"
        self.check("Je ne sais pas, dans un cas", None)

    def test_prose_and_markup(self):
        self.check("The answer is: (B) Bartholin.", "B", "answer_is")
        self.check("So the correct option is D.", "D", "correct_option")
        self.check("[[A]]", "A", "double_bracket")
        self.check(r"\boxed{C}", "C", "boxed")

    def test_multi_letter_and_template(self):
        self.check("Answer: A, D", None, "multi_letter")
        self.check("Answer: $LETTER$", None)
        self.check("", None, "empty")

    def test_option_text(self):
        options = options_dict(["Paris", "Berlin", "Madrid", "Rome"])
        self.check("Answer: Berlin", "B", "option_text", options=options)
        self.check("Die Hauptstadt ist Madrid.", None, options=options)          # no answer keyword
        self.check("The capital is Madrid.", "C", "option_text_en",
                   options=options_dict(["巴黎", "柏林", "马德里", "罗马"]), cross_options=options)

    def test_truncated(self):
        self.assertEqual(parse_mcqa_response("perhaps the answer is B", "length"), (None, "truncated"))
        self.assertEqual(parse_mcqa_response("Answer: B", "stop")[0], "B")

    def test_v1(self):
        self.assertEqual(parse_mcqa_answer_v1("Reasoning...\nAnswer: c")[0], "C")
        self.assertEqual(parse_mcqa_answer_v1("Answer: Because")[0], "B")       # the known v1 behaviour
        self.assertEqual(parse_mcqa_answer_v1("no idea at all, sorry everyone")[0], None)


if __name__ == "__main__":
    unittest.main()
