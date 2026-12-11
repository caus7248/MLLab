const source=require('fs').readFileSync('FinLab.html','utf8').split('<script>')[1].split('</script>')[0]
const ui={firm:{value:'',add(){}},year:{value:'2018'},model:{selectedIndex:0},go:{},main:{}}
const document={getElementById:k=>ui[k],querySelector:k=>ui[k]},Option=String
eval(source+`
for(const f of ['',...firms])for(const year of ['2018','2020','2022','2024'])for(const j of [0,1]){
 ui.firm.value=f;ui.year.value=year;ui.model.selectedIndex=j;run()
 console.log(JSON.stringify([...ui.main.innerHTML.matchAll(/<strong>(.*?)<\\/strong>/g)].map(x=>x[1])))
}`)
