"""Preserve original embedded chart workbooks after an Artifact Tool edit."""
import sys,zipfile,posixpath,json,math,io
from openpyxl import load_workbook
import xml.etree.ElementTree as ET
source,candidate,output=sys.argv[1:4]
changed=set(json.loads(open(sys.argv[4]).read())) if len(sys.argv)>4 else set()
R='http://schemas.openxmlformats.org/package/2006/relationships'
C='http://schemas.openxmlformats.org/package/2006/content-types'
ET.register_namespace('',C)
with zipfile.ZipFile(source) as original,zipfile.ZipFile(candidate) as draft:
    parts={n:draft.read(n) for n in draft.namelist()}
    copied=set()
    for name in original.namelist():
        if '/charts/' not in name or not name.endswith('.xml') or '/_rels/' in name:continue
        matches=[n for n in parts if '/charts/' in n and posixpath.basename(n)==posixpath.basename(name) and '/_rels/' not in n]
        draft_name=name if name in parts else (matches[0] if len(matches)==1 else None)
        if draft_name is None and name in changed:continue
        assert draft_name, f'Original chart path changed: {name}'
        if name in changed:
            # These charts were deliberately reauthored from verified literal
            # evaluation data. Remove imported formulas referring to old workbooks
            # before the finalizer creates fresh editable workbook snapshots.
            chart_ns='http://schemas.openxmlformats.org/drawingml/2006/chart'
            chart=ET.fromstring(parts[draft_name])
            for parent in chart.iter():
                for child in list(parent):
                    if child.tag==f'{{{chart_ns}}}externalData':parent.remove(child)
                    elif child.tag in (f'{{{chart_ns}}}numRef',f'{{{chart_ns}}}strRef'):
                        kind='num' if child.tag.endswith('numRef') else 'str'
                        cache=child.find(f'{{{chart_ns}}}{kind}Cache')
                        assert cache is not None
                        child.tag=f'{{{chart_ns}}}{kind}Lit'
                        child[:]=list(cache)
            parts[draft_name]=ET.tostring(chart,encoding='utf-8',xml_declaration=True)
            changed_rel=posixpath.join(posixpath.dirname(draft_name),'_rels',posixpath.basename(draft_name)+'.rels')
            parts.pop(changed_rel,None)
            continue
        rel=posixpath.join(posixpath.dirname(name),'_rels',posixpath.basename(name)+'.rels')
        if rel not in original.namelist():continue
        # Verify chart caches before restoring the unmodified native chart.
        ns={'c':'http://schemas.openxmlformats.org/drawingml/2006/chart'}
        before=ET.fromstring(original.read(name));after=ET.fromstring(parts[draft_name])
        old_values=[float(v.text) for v in before.findall('.//c:numCache//c:v',ns)]
        new_values=[float(v.text) for v in after.findall('.//c:numCache//c:v',ns)]
        assert len(old_values)==len(new_values) and all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12) for a,b in zip(old_values,new_values)),name
        parts[draft_name]=original.read(name)
        relationships=ET.fromstring(original.read(rel))
        workbook=None
        for item in relationships:
            assert item.get('TargetMode')!='External'
            target=item.get('Target').lstrip('/') if item.get('Target').startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(name),item.get('Target')))
            assert target in original.namelist()
            parts[target]=original.read(target);copied.add(target)
            if target.endswith('.xlsx'):workbook=load_workbook(io.BytesIO(parts[target]),data_only=True)
            item.set('Target','/'+target)
        draft_rel=posixpath.join(posixpath.dirname(draft_name),'_rels',posixpath.basename(draft_name)+'.rels')
        ET.register_namespace('',R)
        parts[draft_rel]=ET.tostring(relationships,encoding='utf-8',xml_declaration=True)
        if workbook is not None:
            # PowerPoint can serialize binary-float tails in an otherwise
            # unchanged cache. Refresh caches from the preserved worksheet.
            for ref in before.findall('.//c:numRef',ns):
                formula=ref.find('c:f',ns)
                if formula is None:continue
                sheet,area=formula.text.rsplit('!',1);sheet=sheet.strip("'")
                cells=[cell for row in workbook[sheet][area] for cell in row]
                points=ref.findall('c:numCache/c:pt/c:v',ns)
                assert len(points)==len(cells)
                for point,cell in zip(points,cells):
                    assert math.isclose(float(point.text),float(cell.value),rel_tol=1e-12,abs_tol=1e-12)
                    point.text=str(cell.value)
            parts[draft_name]=ET.tostring(before,encoding='utf-8',xml_declaration=True)
    content=ET.fromstring(parts['[Content_Types].xml'])
    existing={(x.tag,x.get('Extension'),x.get('PartName')) for x in content}
    for item in ET.fromstring(original.read('[Content_Types].xml')):
        identity=(item.tag,item.get('Extension'),item.get('PartName'))
        if identity not in existing and (item.get('Extension')=='xlsx' or item.get('PartName','').lstrip('/') in copied):content.append(item)
    ET.register_namespace('',C)
    parts['[Content_Types].xml']=ET.tostring(content,encoding='utf-8',xml_declaration=True)
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for n,b in parts.items():z.writestr(n,b)
    print('Preserved original chart data parts:',len(copied))
