"""Insert Artifact Tool's native lag table without re-exporting other slides."""
from pathlib import Path
from zipfile import ZipFile
import copy
import posixpath
import re
import sys
import xml.etree.ElementTree as ET

build = Path(sys.argv[1])
ns = {
    'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'pr': 'http://schemas.openxmlformats.org/package/2006/relationships',
    'ct': 'http://schemas.openxmlformats.org/package/2006/content-types',
}
for prefix in ('p', 'a', 'r'):
    ET.register_namespace(prefix, ns[prefix])

with ZipFile(build / 'source.pptx') as original, ZipFile(build / 'table-objects.pptx') as generated:
    source = ET.fromstring(original.read('ppt/slides/slide31.xml'))
    tree = source.find('p:cSld/p:spTree', ns)
    assert 'Policy Lag' in ''.join(source.itertext())
    incoming = ET.fromstring(generated.read('ppt/slides/slide1.xml')).find('p:cSld/p:spTree', ns)
    # Replace only this slide's objects, including explicit copies of its title
    # and concluding paragraph. Explicit geometry preserves their appearance
    # when importing the revised native tables alongside inherited placeholders.
    raw_source = original.read('ppt/slides/slide31.xml')
    for shape in list(tree):
        if shape.tag in (f"{{{ns['p']}}}sp", f"{{{ns['p']}}}graphicFrame"):
            tree.remove(shape)
    raw_source = re.sub(rb'<p:(sp|graphicFrame)\b.*?</p:\1>', b'', raw_source, flags=re.S)
    next_id = max(int(e.attrib['id']) for e in source.findall('.//p:cNvPr', ns)) + 1
    new_elements = []
    for element in incoming:
        if element.tag not in (f"{{{ns['p']}}}sp", f"{{{ns['p']}}}graphicFrame"):
            continue
        element = copy.deepcopy(element)
        for shape_id in element.findall('.//p:cNvPr', ns):
            shape_id.set('id', str(next_id))
            next_id += 1
        tree.append(element)
        new_elements.append(element)
    assert len(source.findall('.//a:tbl', ns)) == 2

    rels = ET.fromstring(original.read('ppt/slides/_rels/slide31.xml.rels'))
    note_relationships = [e for e in rels if e.get('Type', '').endswith('/notesSlide')]
    assert len(note_relationships) == 1
    note_part = posixpath.normpath(posixpath.join('ppt/slides', note_relationships[0].get('Target')))
    notes = ET.fromstring(original.read(note_part))
    for shape in notes.findall('.//p:sp', ns):
        ph = shape.find('p:nvSpPr/p:nvPr/p:ph', ns)
        if ph is None or ph.get('type') != 'body':
            continue
        body = shape.find('p:txBody', ns)
        for paragraph in list(body.findall('a:p', ns)):
            body.remove(paragraph)
        lines = [
            'Policy lag: condensed mean lag and mean per-seed peak lag',
            'The left table averages the recorded mean_policy_lag across 30 completed seeds. '
            'Within a run, the metric averages learner updates at transition receipt minus '
            'the collector snapshot version over all 20,000 received transitions, including warmup. '
            'The version gap is not elapsed seconds, replay sampling age, or a direct measure of action drift.',
            'Both tasks and every training path have means 173.4786, 188.5314 and 218.5858 '
            'for one, two and four workers, respectively. Rounded table values are 173.5, 188.5 and 218.6. '
            'All 720 completed policies are represented. NAF uses learning rate 0.01; HER candidate fraction is 0.2.',
            'Each right-table cell is the arithmetic mean of max_policy_lag across the 30 seeds '
            'for that task, algorithm, replay strategy and worker count. Each seed contributes its '
            'maximum observed receipt-time version gap. These are mean per-run peaks, not the '
            'largest single peak among all seeds. Values are rounded to one decimal learner update.',
            'Snapshots publish every 64 learner updates; workers refresh at 16-action chunk boundaries. '
            'A bounded queue holds eight chunks. This creates lag even with one collector. '
            'Higher lag does not establish that lag caused a performance difference.',
            'Sources: ddpg/parallel.py (_collector, publish, transition receipt and summary); '
            'results/naf-her-p02-both-tasks-30-seeds/manifest.json; each referenced run summary.json (mean_policy_lag and max_policy_lag). '
            'Transition logs for the NAF HER door seed-zero configurations were checked against their summaries '
            'during analysis.'
        ]
        for text in lines:
            paragraph = ET.SubElement(body, f"{{{ns['a']}}}p")
            run = ET.SubElement(paragraph, f"{{{ns['a']}}}r")
            ET.SubElement(run, f"{{{ns['a']}}}t").text = text

    def xml(root):
        if root.tag == f"{{{ns['ct']}}}Types":
            ET.register_namespace('', ns['ct'])
        elif root.tag == f"{{{ns['pr']}}}Relationships":
            ET.register_namespace('', ns['pr'])
        return ET.tostring(root, encoding='utf-8', xml_declaration=True)
    replacements = {
        # Preserve the source's namespace prefixes and inherited placeholders.
        'ppt/slides/slide31.xml': raw_source.replace(
            b'</p:spTree>', b''.join(xml(e).split(b'?>', 1)[-1].lstrip() for e in new_elements) + b'</p:spTree>'
        ),
        note_part: xml(notes),
    }
    assert len(ET.fromstring(replacements['ppt/slides/slide31.xml']).findall('.//a:tbl', ns)) == 2
    with ZipFile(build / 'candidate.pptx', 'w') as output:
        for entry in original.infolist():
            output.writestr(entry, replacements.get(entry.filename, original.read(entry.filename)))
print('Replaced lag table with editable mean and peak tables on slide 31.')
