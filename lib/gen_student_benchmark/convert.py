from typing import List

from lib.schemas.input_output_schema import StudentInput, TeacherResponse


class StudentBenchmarkConverter:
    def convert(self, responses: List[TeacherResponse]) -> List[StudentInput]:
        student_inputs: List[StudentInput] = []
        for response in responses:
            student_inputs.append(
                StudentInput(
                    instruction=response.question,
                    label=response.output,
                    image=response.image,
                    metadata=response.metdata,
                )
            )
        return student_inputs
