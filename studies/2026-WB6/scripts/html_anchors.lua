-- Turn inline HTML anchors <a id="x"></a> into empty pandoc spans with that id,
-- so they become bookmarks (link targets) in docx while staying invisible in
-- Markdown previews.
function RawInline(el)
  if el.format:match("html") then
    local id = el.text:match('^<a%s+id="([^"]+)"%s*>$')
    if id then return pandoc.Span({}, {id = id}) end
    if el.text:match("^</a>$") then return {} end
  end
end
