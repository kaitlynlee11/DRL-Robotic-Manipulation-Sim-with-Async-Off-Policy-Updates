"""Preserve original embedded chart workbooks after an Artifact Tool edit."""
import sys,zipfile,posixpath
import xml.etree.ElementTree as ET
source,candidate,output=sys.argv[1:]
R='http://schemas.openxmlformats.org/package/2006/relationships'
C='http://schemas.openxmlformats.org/package/2006/content-types'
ET.register_namespace('',C)
with zipfile.ZipFile(source) as original,zipfile.ZipFile(candidate) as draft:
    parts={n:draft.read(n) for n in draft.namelist()}
    copied=set()
    for name in original.namelist():
        if '/charts/' not in name or not name.endswith('.xml') or '/_rels/' in name:continue
        assert name in parts, f'Original chart path changed: {name}'
        rel=posixpath.join(posixpath.dirname(name),'_rels',posixpath.basename(name)+'.rels')
        if rel not in original.namelist():continue
        # Verify chart caches before restoring the unmodified native chart.
        ns={'c':'http://schemas.openxmlformats.org/drawingml/2006/chart'}
        before=ET.fromstring(original.read(name));after=ET.fromstring(parts[name])
        assert [v.text for v in before.findall('.//c:numCache//c:v',ns)]==[v.text for v in after.findall('.//c:numCache//c:v',ns)],name
        parts[name]=original.read(name);parts[rel]=original.read(rel)
        for item in ET.fromstring(original.read(rel)):
            assert item.get('TargetMode')!='External'
            target=posixpath.normpath(posixpath.join(posixpath.dirname(name),item.get('Target')))
            assert target in original.namelist()
            parts[target]=original.read(target);copied.add(target)
    content=ET.fromstring(parts['[Content_Types].xml'])
    existing={(x.tag,x.get('Extension'),x.get('PartName')) for x in content}
    for item in ET.fromstring(original.read('[Content_Types].xml')):
        identity=(item.tag,item.get('Extension'),item.get('PartName'))
        if identity not in existing and (item.get('Extension')=='xlsx' or item.get('PartName','').lstrip('/') in copied):content.append(item)
    parts['[Content_Types].xml']=ET.tostring(content,encoding='utf-8',xml_declaration=True)
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for n,b in parts.items():z.writestr(n,b)
    print('Preserved original chart data parts:',len(copied))
