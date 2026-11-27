EXTRACT = """\
Read this job posting and list what it asks of a candidate.

Split compound requirements so each item names one skill or one kind of experience: \
"Python and FastAPI" becomes two items. Mark an item must_have when the posting presents it \
as required, and nice_to_have when it is described as a plus, valued, preferred or optional. \
When the posting does not say, treat it as must_have. Leave out benefits, salary and \
company description. Keep the wording of the posting for skill names.

<posting>
{posting}
</posting>"""

RESEARCH = """\
You are gathering evidence for a job application. The candidate's profile is a folder of \
documents you can explore with tools. For each requirement below, find the passages in the \
profile that show whether the candidate has it.

This evidence will be used to judge the application and to write a cover letter, and \
everything in that letter must be traceable to the profile. So what matters is finding the \
actual passages, including the absence of them: if several searches for a requirement turn \
up nothing, that is a real finding, and you should move on.

Start by listing the documents. Search one topic at a time, and try synonyms and related \
terms before concluding something is absent. Related experience counts as partial evidence \
(for example, a different vector database, or a similar framework), so look for it when the \
exact term is missing. When every requirement has been looked into, reply with a one-line \
confirmation; the passages you retrieved are passed on automatically.

Position: {title} at {company}

Requirements:
{requirements}"""

ASSESS = """\
Judge how well a candidate meets each requirement of a job posting, using only the evidence \
passages below. They were retrieved from the candidate's own profile documents.

For every requirement, in the same order and with the same skill name and importance:
- met: the passages show direct experience with exactly this.
- partial: the passages show closely related experience, or the skill at a lower level than \
asked (for example, the posting asks for 3 years and the profile shows one project).
- missing: the passages do not show it.

For met and partial, quote the supporting text exactly as it appears in the passage, with \
the file name it came from (the part before " > " in the passage label). Copy the words \
character for character and keep quotes short: the quotes are checked automatically against \
the documents, and a requirement whose quotes cannot be found is treated as missing. Do not \
infer skills from job titles or from what such a person would typically know.

<requirements>
{requirements}
</requirements>

<evidence>
{evidence}
</evidence>"""

DRAFT = """\
Write a cover letter for this application, in {language}.

The letter may only state things supported by the verified evidence below. The candidate \
will send it under their own name, so an invented or inflated claim is worse than a shorter \
letter. Do not claim or imply the skills listed as gaps; you may leave them out, or mention \
one honestly as something the candidate is keen to grow into if it helps the letter.

Lead with the strengths the candidate chose to emphasise, connect them to what the role \
involves day to day, and keep it under 250 words. Write it the way a thoughtful engineer \
writes to another person: concrete, plain, no boilerplate openers. Return only the letter.

Position: {title} at {company}
Responsibilities: {responsibilities}

Emphasise: {emphasis}
Candidate's notes for this letter: {notes}

<verified_evidence>
{evidence}
</verified_evidence>

<gaps>
{gaps}
</gaps>"""
